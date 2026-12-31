// C++17 synthetic RVC v2 48 kHz training fixture. No input files or model
// dependencies. The readback pass checks only files created by this invocation.
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using std::string;
using std::to_string;
using Vec = std::vector<float>;
using Shape = std::array<uint32_t,4>;
static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);

static void check(bool ok,const char* why) {
    if(!ok)throw std::runtime_error(why);
}
static size_t count(Shape shape) {
    size_t size=1;
    for(auto d:shape) {
        check(d && d<=64000000/size,"Bad tensor dimensions");
        size*=d;
    }
    return size;
}

// SplitMix64. Convert the high 23 bits to midpoints to avoid all-zero
// rows even in very small weight-normalized filters.
struct Rng {
    uint64_t state;
    float symmetric() {
        uint64_t z=(state+=0x9e3779b97f4a7c15ULL);
        z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
        z=(z^(z>>27))*0x94d049bb133111ebULL;
        z^=z>>31;
        return (float(z>>41)+0.5f)*0x1p-22f-1.f;
    }
};

struct Records {
    std::FILE* file;
    bool verify;
    unsigned tensors=0;
    uint64_t floats=0;
    Records(const fs::path& path,bool reading):file(nullptr),verify(reading) {
        // Creation of the entire run directory is exclusive. Also reject
        // existing files and dangling links inside the newly created tree.
        const auto status=fs::symlink_status(path);
        check(verify?fs::is_regular_file(status):status.type()==fs::file_type::not_found,
              "Unexpected file in new output directory");
        file=std::fopen(path.string().c_str(),verify?"rb":"wb");
        check(file!=nullptr,"Cannot create a new output or read it back");
    }
    Records(const Records&)=delete;
    Records& operator=(const Records&)=delete;
    ~Records(){if(file)std::fclose(file);}
    void bytes(const void* p,size_t len) {
        if(!verify) {
            check(std::fwrite(p,1,len,file)==len,"Short write");
            return;
        }
        char buf[32768];
        auto data=static_cast<const char*>(p);
        while(len) {
            const auto n=std::min(sizeof(buf),len);
            check(std::fread(buf,1,n,file)==n && !std::memcmp(buf,data,n),"Readback mismatch");
            len-=n;
            data+=n;
        }
    }
    void put(const string& key,Shape shape,const Vec& data) {
        check(!key.empty() && key.size()<=512 && data.size()==count(shape),"Bad tensor header");
        for(float x:data)check(std::isfinite(x),"Nonfinite tensor");
        const auto len=uint32_t(key.size());
        bytes(&len,4);
        bytes(key.data(),len);
        bytes(shape.data(),16);
        bytes(data.data(),4*data.size());
        floats+=data.size();
        ++tensors;
    }
    void finish(unsigned expected) {
        check(tensors==expected && floats<=200000000,"Bad record count");
        if(verify)check(std::fgetc(file)==EOF && !std::ferror(file),"Unexpected trailing bytes");
        const int status=std::fclose(file);
        file=nullptr;
        check(status==0,"File close failed");
    }
};

struct Network {
    Records& out;
    Rng rng;
    void tensor(const string& key,Shape s,float radius,float offset=0.f) {
        Vec v(count(s),offset);
        if(radius!=0.f)for(auto& a:v)a+=radius*rng.symmetric();
        out.put(key,s,v);
    }
    void plain(const string& name,int in,int channels,int k=1,float gain=.55f,bool bias=true) {
        tensor(name+".weight",{unsigned(channels),unsigned(in),unsigned(k),1},
               gain*std::sqrt(3.f/(in*k)));
        if(bias)tensor(name+".bias",{unsigned(channels),1,1,1},0);
    }
    // PyTorch's default weight norm reduces all dimensions except dim 0.
    // A ConvTranspose1d has the input dimension first.
    void norm(const string& name,int in,int channels,int k,float gain,bool transpose=false) {
        const auto rows=unsigned(transpose?in:channels);
        const auto width=unsigned(transpose?channels:in);
        tensor(name+".bias",{unsigned(channels),1,1,1},0);
        tensor(name+".weight_g",{rows,1,1,1},0,gain);
        tensor(name+".weight_v",{rows,width,unsigned(k),1},std::sqrt(3.f/(width*k)));
    }
    void decoder() {
        const string d="g.dec.";
        tensor(d+"m_source.l_linear.weight",{1,1,1,1},0,.7f);
        tensor(d+"m_source.l_linear.bias",{1,1,1,1},0);
        const int noise[]={80,8,4,1},up[]={24,20,4,4};
        for(int i=0;i<4;i++)plain(d+"noise_convs."+to_string(i),1,256>>i,noise[i]);
        plain(d+"conv_pre",192,512,7);
        for(int i=0;i<4;i++)norm(d+"ups."+to_string(i),512>>i,256>>i,up[i],.67f,true);
        for(int i=0;i<12;i++) {
            int c=256>>(i/3);
            for(int stack=1;stack<=2;stack++)for(int j=0;j<3;j++)
                norm(d+"resblocks."+to_string(i)+".convs"+to_string(stack)+"."+to_string(j),
                     c,c,3+4*(i%3),.50f);
        }
        plain(d+"conv_post",32,1,7,.55f,false);
        plain(d+"cond",256,512);
    }
    void wavenet(const string& key,int layers) {
        for(int i=0;i<layers;i++)norm(key+"in_layers."+to_string(i),192,384,5,.42f);
        for(int i=0;i<layers;i++)
            norm(key+"res_skip_layers."+to_string(i),192,i+1==layers?192:384,1,.44f);
        norm(key+"cond_layer",256,384*layers,1,.48f);
    }
    void posteriorAndFlow() {
        plain("g.enc_q.pre",1025,192,1,.35f);
        wavenet("g.enc_q.enc.",16);
        plain("g.enc_q.proj",192,384,1,.20f);
        for(int i=0;i<4;i++) {
            const string key="g.flow.flows."+to_string(2*i)+".";
            plain(key+"pre",96,192);
            wavenet(key+"enc.",3);
            plain(key+"post",192,96,1,.15f);
        }
        Vec speaker(109*256,0.f);
        for(int i=0;i<256;i++)speaker[i]=.12f*rng.symmetric();
        out.put("g.emb_g.weight",{109,256,1,1},speaker);
    }
    void prior() {
        plain("g.enc_p.emb_phone",768,192);
        tensor("g.enc_p.emb_pitch.weight",{256,192,1,1},.065f);
        const string e="g.enc_p.encoder.";
        for(int i=0;i<6;i++) {
            const string a=e+"attn_layers."+to_string(i)+".";
            tensor(a+"emb_rel_k",{1,21,96,1},.12f);
            tensor(a+"emb_rel_v",{1,21,96,1},.12f);
            for(char k:string("qkvo"))plain(a+"conv_"+k,192,192);
        }
        for(int half=1;half<=2;half++) {
            if(half==2)for(int i=0;i<6;i++) {
                const string f=e+"ffn_layers."+to_string(i)+".";
                plain(f+"conv_1",192,768,3);
                plain(f+"conv_2",768,192,3);
            }
            for(int i=0;i<6;i++) {
                const string key=e+"norm_layers_"+to_string(half)+"."+to_string(i)+".";
                tensor(key+"gamma",{192,1,1,1},0,1);
                tensor(key+"beta",{192,1,1,1},0);
            }
        }
        plain("g.enc_p.proj",192,384,1,.16f);
    }
    void discriminators() {
        const int in[]={1,4,4,4,4,1024},outC[]={16,64,256,1024,1024,1024};
        const int k[]={15,41,41,41,41,5},period[]={1,32,128,512,1024,1024};
        for(int d=0;d<9;d++) {
            const string key="d.discriminators."+to_string(d)+".";
            for(int i=0;i<(d?5:6);i++)
                norm(key+"convs."+to_string(i),d?period[i]:in[i],d?period[i+1]:outC[i],d?5:k[i],.85f);
            norm(key+"conv_post",1024,1,3,.65f);
        }
    }
    void write() {
        decoder();posteriorAndFlow();prior();discriminators();
        out.finish(725);
    }
};

constexpr int fftLen=2048,bins=1025,frames=36,hop=480,samples=hop*frames,rate=48000;
constexpr double pi=3.14159265358979323846;
using Complex=std::complex<double>;
static void fft(std::array<Complex,fftLen>& a) {
    for(int i=1,j=0;i<fftLen;i++) {
        int bit=fftLen/2;
        for(;j&bit;bit>>=1)j^=bit;
        j^=bit;
        if(i<j)std::swap(a[i],a[j]);
    }
    for(int n=2;n<=fftLen;n*=2) {
        const auto step=std::polar(1.,-2*pi/n);
        for(int base=0;base<fftLen;base+=n) {
            Complex twiddle=1.;
            for(int j=0;j<n/2;j++,twiddle*=step) {
                const auto even=a[base+j],odd=a[base+j+n/2]*twiddle;
                a[base+j]=even+odd;
                a[base+j+n/2]=even-odd;
            }
        }
    }
}

static void clip(Records& out,uint64_t seed,int id) {
    Rng rng{seed+uint64_t(id+1)*0x513b8617d5b111d3ULL};
    Vec wave(samples),sine(samples),phone(768*frames),pitch(frames),eps(192*frames);
    Vec win(fftLen),spec(bins*frames),bank(128*bins),target(128*frames);
    for(auto& x:phone)x=.19f*rng.symmetric();
    for(auto& x:eps) {
        x=rng.symmetric();
        x+=rng.symmetric();
        x+=rng.symmetric();
    }
    // Synthetic sweep plus noise, never a recording. Vary both inputs and
    // targets across the two examples to exercise batched indexing.
    double phase=0;
    for(int frame=0;frame<frames;frame++) {
        const double hz=id?248.-frame*1.1:126.+frame*1.5;
        pitch[frame]=float(std::round(1+254*std::log((700+hz)/750.)/std::log(1800./750.)));
        check(pitch[frame]>=1 && pitch[frame]<=255,"Bad coarse pitch");
        for(int j=0;j<hop;j++) {
            int t=frame*hop+j;
            phase+=2*pi*hz/rate;
            sine[t]=float(.10*std::sin(phase)+.003*rng.symmetric());
            wave[t]=float(.065*std::sin(phase)+.021*std::sin(2*phase)+.012*rng.symmetric());
        }
    }
    for(int j=0;j<fftLen;j++)win[j]=float(.5-.5*std::cos(2*pi*j/fftLen));
    for(int t=0;t<frames;t++) {
        std::array<Complex,fftLen> a;
        for(int j=0;j<fftLen;j++) {
            int p=t*hop+j-(fftLen-hop)/2;
            if(p<0)p=-p;
            if(p>=samples)p=2*samples-2-p;
            a[j]=wave[p]*win[j];
        }
        fft(a);
        for(int k=0;k<bins;k++)spec[k*frames+t]=float(std::sqrt(std::norm(a[k])+2e-7));
    }
    // Shared triangular filters on a log-mel scale, unit area per row.
    auto hz=[](int m){return 700.*std::expm1(m*std::log1p(rate/1400.)/129.);};
    for(int m=0;m<128;m++) {
        double left=hz(m),mid=hz(m+1),right=hz(m+2),total=0;
        for(int k=0;k<bins;k++) {
            const double f=double(k)*rate/fftLen;
            float v=float(std::max(0.,std::min((f-left)/(mid-left),(right-f)/(right-mid))));
            bank[m*bins+k]=v;
            total+=v;
        }
        check(total>0.,"Empty synthetic filter");
        for(int k=0;k<bins;k++)bank[m*bins+k]/=float(total);
        for(int t=0;t<frames;t++) {
            double sum=0;
            for(int k=0;k<bins;k++)sum+=bank[m*bins+k]*spec[k*frames+t];
            target[m*frames+t]=float(std::log(std::max(2e-6,sum)));
        }
    }
    out.put("phone",{1,768,frames,1},phone);out.put("pitch",{1,1,frames,1},pitch);
    out.put("eps",{1,192,frames,1},eps);out.put("spec",{1,bins,frames,1},spec);
    out.put("sine",{1,1,samples,1},sine);out.put("wave",{1,1,samples,1},wave);
    out.put("target",{1,128,frames,1},target);out.put("basis",{128,bins,1,1},bank);
    out.put("window",{fftLen,1,1,1},win);
    out.finish(9);
}

static void fresh(const fs::path& dir) {
    check(fs::create_directory(dir) && !fs::is_symlink(dir) && fs::is_empty(dir),
          "Output must be a new directory. Existing directories are never reused.");
}
int main(int argc,char** argv)try {
    const uint32_t one=1;
    check(*reinterpret_cast<const unsigned char*>(&one)==1,"Little endian required");
    check(argc==2 || argc==3,"Usage: fixture run-NAME [SEED]");
    const string name=argv[1];
    check(name.size()>4 && name.size()<=48 && name.rfind("run-",0)==0 &&
          name.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-")==string::npos,
          "Choose a new child directory named run-NAME (ASCII letters, digits, _ or -)");
    uint64_t seed=1234;
    if(argc==3) {
        const string arg=argv[2];
        const auto end=arg.data()+arg.size();
        const auto result=std::from_chars(arg.data(),end,seed);
        check(result.ec==std::errc{} && result.ptr==end,"Expected unsigned decimal seed");
    }
    const fs::path root(name),work=root/"work",clips=work/"mbclips";
    fresh(root);fresh(work);fresh(clips);
    for(bool verify:{false,true}) {
        Records init(work/"init.bin",verify);
        Network{init,{seed}}.write();
        for(int i=0;i<2;i++) {
            Records example(clips/(i?"0001.bin":"0000.bin"),verify);
            clip(example,seed,i);
        }
        std::cout<<(verify?"Verified ":"Created ")<<init.tensors<<" parameter tensors ("
                 <<init.floats<<" floats) and 2 synthetic clips, seed "<<seed<<"\n";
    }
    return 0;
}catch(const std::exception& e){
    std::cerr<<"fixture: "<<e.what()<<"\n";
    return 1;
}
