#pragma once
// Local tensor records: name length, name, padded NCHW, FP32 values.
// This internal format is for trusted, locally prepared lab inputs only.
struct Record{
    string key;
    int d[4];
    vector<float> values;
};
static vector<Record> readFile(const std::filesystem::path& path){
    std::ifstream in(path,std::ios::binary);
    require(in.good(),"cannot read "+path.u8string());
    vector<Record> r;
    size_t used=0;
    while(in.peek()!=EOF){
        uint32_t l=0;in.read((char*)&l,4);require(l>0&&l<=512&&r.size()<1024,"record name");
        r.emplace_back();auto& a=r.back();a.key.resize(l);
        in.read(a.key.data(),l);in.read((char*)a.d,16);
        require(in.good(),"truncated record");
        size_t count=1;
        for(auto i:a.d){require(i>0&&size_t(i)<=64000000/count,"invalid extent");count*=i;}
        used+=count;require(used<=200000000,"record limit");
        a.values.resize(count);in.read((char*)a.values.data(),4*count);
        require(in.good(),"short record");
        const bool pitch=a.key=="pitch";
        for(auto x:a.values){
            if(!std::isfinite(x))throw std::runtime_error("nonfinite "+a.key);
            if(pitch)require(x>=0&&x<=255&&float(int(x))==x,"invalid pitch");
        }
    }
    return r;
}
struct Output{
    std::ofstream f;
    explicit Output(const std::filesystem::path& p):f(p,std::ios::binary){f.exceptions(std::ios::failbit|std::ios::badbit);}
    void raw(string key,int n,int c,int h,int w,const float* data){
        unsigned l=unsigned(key.size());
        int shape[]={n,c,h,w};
        f.write((char*)&l,4);f.write(key.data(),l);f.write((char*)shape,16);
        f.write((const char*)data,4*n*c*h*w);
    }
    void save(string key,T t,bool grad=false){
        vector<float> tmp(t->size());
        cu(cudaMemcpy(tmp.data(),grad?t->g:t->x,4*tmp.size(),cudaMemcpyDeviceToHost));
        for(float a:tmp)if(!std::isfinite(a))throw std::runtime_error("non-finite "+key);
        raw(key,t->n,t->c,t->h,t->w,tmp.data());
    }
};
struct Rate{int n;float mscale,vscale;};
__global__ void adamRate(Rate* r,double lr){
    int step=++r->n;
    r->mscale=float(-lr/(1.-pow(.8,step)));r->vscale=float(sqrt(1.-pow(.99,step)));
}
__global__ void adamStep(float* x,float* grad,float* m,float* v,int count,const Rate* r,float decay){
    int i=256*blockIdx.x+threadIdx.x;
    if(i>=count)return;
    float g=grad[i];
    float ma=m[i]=fmaf(.2f,g-m[i],m[i]);
    float va=v[i]=fmaf(.01f*g,g,.99f*v[i]);
    float old=__fmul_rn(x[i],decay);
    x[i]=__fadd_rn(old,(r->mscale*ma)/(sqrtf(va)/r->vscale+1e-9f));
}
struct Group{
    int count=0;
    float *x=nullptr,*grad=nullptr,*m=nullptr,*v=nullptr;
    Rate* rate=nullptr;
    cudaStream_t s;
    string prefix;
    vector<std::pair<T,size_t>> ranges;
    ~Group(){if(x)cudaFree(x);if(rate)cudaFree(rate);}
    Group(Tape& a,const vector<Record>& data,string key):s(a.stream),prefix(key){
        for(auto& p:data)if(p.key.compare(0,2,key)==0)count+=int((p.values.size()+63)&~size_t(63));
        require(count>0,"missing params "+key);
        cu(cudaMalloc(&x,size_t(count)*16));cu(cudaMalloc(&rate,sizeof(Rate)));
        grad=x+count;m=grad+count;v=m+count;
        int offset=0;
        for(size_t i=0;i<data.size();i++){
            auto& p=data[i];if(p.key.compare(0,2,key))continue;
            T t=a.record(p.d[0],p.d[1],p.d[2],p.d[3],x+offset,grad+offset);
            ranges.emplace_back(t,i);
            require(a.params.emplace(p.key,t).second,"duplicate "+p.key);
            offset+=(t->size()+63)&~63;
        }
        reset(data);
    }
    void reset(const vector<Record>& data){
        cu(cudaMemsetAsync(x,0,size_t(count)*16,s));
        cu(cudaMemsetAsync(rate,0,sizeof(Rate),s));
        for(auto& p:ranges)cu(cudaMemcpyAsync(p.first->x,data.at(p.second).values.data(),p.first->size()*4,cudaMemcpyHostToDevice,s));
        cu(cudaStreamSynchronize(s));
    }
    void zero(){cu(cudaMemsetAsync(grad,0,size_t(count)*4,s));}
    void update(double lr){
        adamRate<<<1,1,0,s>>>(rate,lr);
        adamStep<<<blocks(count),256,0,s>>>(x,grad,m,v,count,rate,float(1.-lr*.01));
    }
    void save(Output& out,const vector<Record>& data,bool gradients){
        vector<float> values(count);
        cu(cudaMemcpy(values.data(),gradients?grad:x,count*4,cudaMemcpyDeviceToHost));
        for(auto& p:ranges){
            auto t=p.first;
            const auto& key=data[p.second].key;
            const float* a=values.data()+(t->x-x);
            for(int i=0;i<t->size();i++)if(!std::isfinite(a[i]))throw std::runtime_error("nonfinite "+key);
            out.raw(key,t->n,t->c,t->h,t->w,a);
        }
    }
};
inline void feed(Tape& a,const vector<Record>& input){
    require(input.size()==9,"expected 9 input tensors");
    for(auto& d:input){
        bool common=d.key=="basis"||d.key=="window";
        require(common||d.d[0]==1,"each input record must describe one clip");
        auto x=a.make(common?d.d[0]:a.batch,d.d[1],d.d[2],d.d[3],false);
        require(a.inputs.emplace(d.key,x).second,"duplicate input");
        cu(cudaMemcpyAsync(x->x,d.values.data(),d.values.size()*4,cudaMemcpyHostToDevice,a.stream));
    }
    cu(cudaStreamSynchronize(a.stream));
    rvenc::shape(a.input("sine"),a.batch,1,17280);
    rvenc::shape(a.input("wave"),a.batch,1,17280);
    rvenc::shape(a.input("basis"),128,1025,1);
    rvenc::shape(a.input("window"),2048,1,1);
    rvenc::shape(a.input("target"),a.batch,128,36);
}
struct Dataset{
    struct Column{float* dst;float* src;size_t stride;};
    std::map<string,Column> fields;
    Arena data;
    int count=1,batch;
    cudaStream_t s;
    Dataset(Tape& a,const string& dataset,const std::filesystem::path& work):batch(a.batch),s(a.stream){
        if(dataset.empty()){
            require(batch==1,"multi-batch needs --dataset");
            feed(a,readFile(work/"input.bin"));return;
        }
        require(dataset=="clips"||dataset=="mbclips","unsupported --dataset");
        vector<std::filesystem::path> paths;
        for(auto& f:std::filesystem::directory_iterator(work/dataset)){
            auto stem=f.path().stem().string();
            if(f.path().extension()==".bin"&&stem.size()==4&&stem.find_first_not_of("0123456789")==string::npos)
                paths.push_back(f.path());
        }
        require(paths.size()>=size_t(batch)&&paths.size()<=1024,"expected batch..1024 clips");
        count=int(paths.size());
        std::sort(paths.begin(),paths.end());
        auto first=readFile(paths[0]);
        feed(a,first);
        std::map<string,const Record*> layout;
        for(auto& p:first){
            layout.emplace(p.key,&p);
            if(p.key!="basis"&&p.key!="window"){
                size_t n=p.values.size();
                fields[p.key]={a.input(p.key)->x,data.take(n*count),n};
            }
        }
        for(int i=0;i<count;i++){
            auto rec=readFile(paths[i]);auto keys=layout;
            for(auto& item:rec){
                auto& ref=*keys.at(item.key);
                require(std::equal(item.d,item.d+4,ref.d),"inconsistent dataset shape");
                keys.erase(item.key);
                if(item.key=="basis"||item.key=="window"){
                    require(item.values==ref.values,"inconsistent analysis parameters");continue;
                }
                auto& col=fields.at(item.key);
                cu(cudaMemcpyAsync(col.src+col.stride*i,item.values.data(),col.stride*4,cudaMemcpyHostToDevice,s));
            }
            require(keys.empty(),"missing dataset key");
            cu(cudaStreamSynchronize(s));
        }
        select(0);
    }
    void select(int64_t i){
        int start=int((int64_t(i)*batch)%count),n=std::min(batch,count-start);
        for(auto& entry:fields){
            auto& col=entry.second;
            cu(cudaMemcpyAsync(col.dst,col.src+col.stride*start,col.stride*n*4,cudaMemcpyDeviceToDevice,s));
            if(n<batch)cu(cudaMemcpyAsync(col.dst+col.stride*n,col.src,col.stride*(batch-n)*4,cudaMemcpyDeviceToDevice,s));
        }
    }
};
