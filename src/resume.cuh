#pragma once
// Internal RVC training state v3 (little endian), with v1 and v2 import.
// The caller stops training and synchronizes the stream before either call.
// Tensor storage is never replaced, so any captured graph keeps its pointers.
#include <climits>
#include <cstring>
#include <filesystem>
#include <iostream>

struct ResumeOptions {
    int batch=1, precision=0, autoScale=0, interval=0, scale=1, good=0, accum=1;
};

namespace train_resume {
static_assert(sizeof(int)==4 && sizeof(float)==4);
constexpr unsigned chunkFloats=1u<<20; // 4 MiB of host staging space
constexpr int maxStep=INT_MAX-100000;  // room for one full trainer invocation
namespace fs=std::filesystem;

inline void checkStep(int n) {
    require(n>=0 && n<=maxStep,"invalid checkpoint step count");
}
inline int step(const Group& g) {
    Rate r{};
    cu(cudaMemcpy(&r,g.rate,sizeof(r),cudaMemcpyDeviceToHost));
    return r.n;
}
inline void setStep(Group& g,int completed) {
    // adamRate replaces both bias-correction factors before the next update.
    Rate r{completed,0.f,0.f};
    cu(cudaMemcpyAsync(g.rate,&r,sizeof(r),cudaMemcpyHostToDevice,g.s));
    cu(cudaStreamSynchronize(g.s));
}

// Serialize only the local, already validated shapes. Compare those bytes on
// load so neither sizes nor strings from disk control any allocation.
inline vector<char> layout(const Group& gen,const Group& disc,const vector<Record>& initial) {
    vector<char> result;
    auto append=[&](const void* p,size_t len){
        auto a=static_cast<const char*>(p);
        result.insert(result.end(),a,a+len);
    };
    auto number=[&](uint32_t n){append(&n,4);};
    require(initial.size()<=1024 && gen.ranges.size()+disc.ranges.size()==initial.size(),
            "checkpoint record count mismatch");
    number(uint32_t(initial.size()));
    auto group=[&](const Group& g,const string& prefix){
        require(g.prefix==prefix && g.count>0 && g.count<=201000000 &&
                g.x && g.m && g.v && g.rate,"invalid checkpoint group "+prefix);
        number(uint32_t(g.count));
        number(uint32_t(g.ranges.size()));
        size_t offset=0,r=0;
        for(size_t i=0;i<initial.size();i++) {
            const auto& src=initial[i];
            if(src.key.compare(0,2,prefix))continue;
            require(r<g.ranges.size() && g.ranges[r].second==i &&
                    src.key.size()>2 && src.key.size()<=512,"checkpoint parameter order");
            auto t=g.ranges[r++].first;
            require(t && t->n==src.d[0] && t->c==src.d[1] && t->h==src.d[2] && t->w==src.d[3],
                    "checkpoint shape mismatch "+src.key);
            size_t count=1;
            for(int n:src.d){
                require(n>0 && size_t(n)<=64000000/count,"invalid checkpoint dimensions");
                count*=n;
            }
            require(count==src.values.size() && offset+count<=size_t(g.count) && t->x==g.x+offset,
                    "checkpoint tensor span "+src.key);
            number(uint32_t(i));number(uint32_t(offset));number(uint32_t(src.key.size()));
            append(src.key.data(),src.key.size());append(src.d,sizeof(src.d));
            offset+=(count+63)&~size_t(63);
        }
        require(r==g.ranges.size() && offset==size_t(g.count),"checkpoint group size mismatch");
    };
    group(gen,"g.");group(disc,"d.");
    return result;
}

struct File {
    HANDLE handle=INVALID_HANDLE_VALUE;
    fs::path path;
    bool temporary=false;
    File(const fs::path& name,bool writing):path(name) {
        if(writing)path+=L".tmp-"+std::to_wstring(GetCurrentProcessId())+L"-"+
                          std::to_wstring(GetCurrentThreadId())+L"-"+std::to_wstring(GetTickCount64());
        // No concurrent writer or rename between the validation and copy passes.
        handle=CreateFileW(path.c_str(),writing?GENERIC_WRITE:GENERIC_READ,writing?0:FILE_SHARE_READ,
                           nullptr,writing?CREATE_NEW:OPEN_EXISTING,FILE_FLAG_SEQUENTIAL_SCAN,nullptr);
        if(handle==INVALID_HANDLE_VALUE)
            throw std::runtime_error("cannot open checkpoint (Win32 "+std::to_string(GetLastError())+")");
        temporary=writing;
    }
    File(const File&)=delete;
    File& operator=(const File&)=delete;
    ~File(){
        if(handle!=INVALID_HANDLE_VALUE)CloseHandle(handle);
        if(temporary)DeleteFileW(path.c_str());
    }
    void write(const void* data,DWORD bytes) {
        DWORD done=0;
        require(WriteFile(handle,data,bytes,&done,nullptr) && done==bytes,"checkpoint write failed");
    }
    void read(void* data,DWORD bytes) {
        DWORD done=0;
        require(ReadFile(handle,data,bytes,&done,nullptr) && done==bytes,"truncated checkpoint");
    }
    void commit(const fs::path& target) {
        require(FlushFileBuffers(handle)!=0,"checkpoint flush failed");
        require(CloseHandle(handle)!=0,"checkpoint close failed");
        handle=INVALID_HANDLE_VALUE;
        if(!MoveFileExW(path.c_str(),target.c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH))
            throw std::runtime_error("cannot publish checkpoint (Win32 "+std::to_string(GetLastError())+")");
        temporary=false;
    }
};

// Integrity check for accidental corruption, not a model authentication tag.
inline uint64_t checksum(const float* values,unsigned n,bool variance,uint64_t index,int completed) {
    uint64_t h=14695981039346656037ull ^ (uint64_t(completed)<<32) ^ index;
    for(unsigned i=0;i<n;i++) {
        const float v=values[i];
        if(!std::isfinite(v) || (variance && v<0.f))
            throw std::runtime_error("invalid checkpoint parameter or Adam moment");
        uint32_t bits;
        std::memcpy(&bits,values+i,sizeof(bits));
        h=(h^bits)*1099511628211ull;
    }
    return h;
}
enum class Pass { save, verify, restore };
inline void payload(File& file,const Group& gen,const Group& disc,int completed,Pass pass) {
    vector<float> host(chunkFloats);
    uint64_t index=0;
    for(auto g:{&gen,&disc})for(auto data:{g->x,g->m,g->v}) {
        for(unsigned first=0;first<unsigned(g->count);first+=chunkFloats,++index) {
            const unsigned n=std::min(chunkFloats,unsigned(g->count)-first);
            const DWORD bytes=n*4;
            uint64_t tag;
            if(pass==Pass::save) {
                cu(cudaMemcpy(host.data(),data+first,bytes,cudaMemcpyDeviceToHost));
                tag=checksum(host.data(),n,data==g->v,index,completed);
                file.write(host.data(),bytes);file.write(&tag,sizeof(tag));
            } else {
                file.read(host.data(),bytes);file.read(&tag,sizeof(tag));
                if(pass==Pass::verify) {
                    require(tag==checksum(host.data(),n,data==g->v,index,completed),
                            "checkpoint block checksum mismatch");
                } else {
                    cu(cudaMemcpyAsync(data+first,host.data(),bytes,cudaMemcpyHostToDevice,g->s));
                    cu(cudaStreamSynchronize(g->s));
                }
            }
        }
    }
}
// v2 inserts six signed 32-bit words and their 64-bit integrity tag
// immediately after completed. Both versions use exactly the same tensor
// layout, per-chunk tags, parameters and first/second moment arrays.
constexpr char magic[8]={'R','V','C','A','D','A','M',3};
struct OptionsBlock {
    int words[7];
    explicit OptionsBlock(const ResumeOptions& o):
        words{o.batch,o.precision,o.autoScale,o.interval,o.scale,o.good,o.accum} {}
    ResumeOptions decode() const {
        return {words[0],words[1],words[2],words[3],words[4],words[5],words[6]};
    }
    uint64_t tag(int completed,const vector<char>& layoutBytes,char version=3) const {
        uint64_t h=14695981039346656037ull;
        auto append=[&](const void* data,size_t n) {
            auto p=static_cast<const unsigned char*>(data);
            for(size_t i=0;i<n;++i)h=(h^p[i])*1099511628211ull;
        };
        append(magic,sizeof(magic)-1);append(&version,1);
        append(&completed,sizeof(completed));
        append(words,(version==2?6:7)*sizeof(int));
        append(layoutBytes.data(),layoutBytes.size());
        return h;
    }
};
inline void validate(const ResumeOptions& o) {
    require(o.batch>=1 && o.batch<=96,"invalid checkpoint batch size");
    require(o.accum>=1 && o.accum<=4096/o.batch,"invalid checkpoint accumulation");
    require(o.precision>=0 && o.precision<=2,"invalid checkpoint precision");
    require(o.autoScale==0 || o.autoScale==1,"invalid checkpoint scaling mode");
    require(o.scale>=1 && o.scale<=65536 && (o.scale&(o.scale-1))==0,
            "checkpoint scale must be a power of two in [1,65536]");
    require(o.interval>=o.autoScale && o.interval<=1000000,"invalid checkpoint growth interval");
    require(o.autoScale ? (o.good>=0 && o.good<o.interval) : o.good==0,
            "invalid checkpoint consecutive good step count");
}
inline void checkResume(const ResumeOptions& saved,const ResumeOptions& current) {
    validate(saved);
    require(saved.batch==current.batch,"checkpoint batch size does not match --batch");
    require(saved.accum==current.accum,"checkpoint accumulation does not match --accum");
    require(saved.precision==current.precision,"checkpoint precision does not match --precision");
    require(saved.autoScale==current.autoScale,"checkpoint automatic scaling mode mismatch");
    if(saved.autoScale)
        require(saved.interval==current.interval,"checkpoint scale growth interval mismatch");
}
} // namespace train_resume

inline void saveState(const std::filesystem::path& path,const Group& gen,const Group& disc,
                      const vector<Record>& initial,int completed,const ResumeOptions& opts) {
    namespace st=train_resume;
    st::checkStep(completed);
    st::validate(opts);
    auto meta=st::layout(gen,disc,initial);
    require(st::step(gen)==completed && st::step(disc)==completed,"checkpoint optimizer steps differ");
    const std::filesystem::path target(path);
    st::File file(target,true);
    st::OptionsBlock block(opts);
    const auto integrity=block.tag(completed,meta);
    file.write(st::magic,sizeof(st::magic));file.write(&completed,sizeof(completed));
    file.write(block.words,sizeof(block.words));file.write(&integrity,sizeof(integrity));
    file.write(meta.data(),DWORD(meta.size()));
    st::payload(file,gen,disc,completed,st::Pass::save);
    file.commit(target);
}

inline int loadState(const std::filesystem::path& path,Group& gen,Group& disc,const vector<Record>& initial,
                     ResumeOptions& opts) {
    namespace st=train_resume;
    auto expected=st::layout(gen,disc,initial);
    st::File file(std::filesystem::path(path),false);
    char tag[sizeof(st::magic)];
    file.read(tag,sizeof(tag));
    const int version=tag[sizeof(tag)-1];
    require(!std::memcmp(tag,st::magic,sizeof(tag)-1) && version>=1 && version<=3,
            "invalid checkpoint format or version");
    require(version!=1 || opts.accum==1,"v1 checkpoint has no accumulation metadata");
    int completed;
    file.read(&completed,sizeof(completed));
    st::checkStep(completed);
    ResumeOptions saved{};
    if(version>=2){
        st::OptionsBlock block(saved);
        uint64_t integrity;
        file.read(block.words,(version==2?6:7)*sizeof(int));
        file.read(&integrity,sizeof(integrity));
        require(integrity==block.tag(completed,expected,char(version)),"checkpoint metadata checksum mismatch");
        saved=block.decode();
        st::checkResume(saved,opts);
    }
    vector<char> actual(expected.size());
    file.read(actual.data(),DWORD(actual.size()));
    require(actual==expected,"checkpoint layout does not match this model");
    LARGE_INTEGER zero{},begin{};
    require(SetFilePointerEx(file.handle,zero,&begin,FILE_CURRENT)!=0,"checkpoint position failed");
    // Reject a bad record or trailer before changing weights, moments or scale.
    st::payload(file,gen,disc,completed,st::Pass::verify);
    char trailer;
    DWORD done=0;
    require(ReadFile(file.handle,&trailer,1,&done,nullptr) && done==0,"unexpected checkpoint trailer");
    require(SetFilePointerEx(file.handle,begin,nullptr,FILE_BEGIN)!=0,"checkpoint rewind failed");
    st::payload(file,gen,disc,completed,st::Pass::restore);
    st::setStep(gen,completed);st::setStep(disc,completed);
    if(version==1){
        std::cerr<<"Checkpoint v1: no batch, precision or scaler metadata. "
                   "Keeping the caller's settings without compatibility checks."<<std::endl;
    }else if(saved.autoScale){
        opts.scale=saved.scale;
        opts.good=saved.good;
    }
    return completed;
}
