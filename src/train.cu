// Fixed-shape RVC v2 trainer. The measured path never calls Python or ATen.
#include "tape.cuh"
#include "conv.cuh"
#include "net.cuh"
#include "encoder.cuh"
#include "mel.cuh"
#include <filesystem>
#include "data.cuh"
#include "accumulate.cuh"
#include "resume.cuh"
#include "train_api.h"
#include <mutex>
using Clock=std::chrono::steady_clock;
__global__ void seed(float* g){*g=1.f;}
__global__ void logLoss(float* dst,int* index,const float* d,const float* mel,const float* kl,const float* fm,const float* adv){
    float* row=dst+((*index)++)*6;
    row[0]=*d;row[1]=*mel;row[2]=*kl;row[3]=*fm;row[4]=*adv;row[5]=*adv+*fm+*mel+*kl;
}
void barrier(string name){
#ifndef RVT_BUILD_DLL
    std::cout<<name<<std::endl;
    auto env=std::getenv("VC_LAB_MEASURE");
    if(env&&string(env)=="1"){string v;require(bool(std::getline(std::cin,v)),"benchmark worker lost controller");}
#endif
}
static int integerOption(const string& flag,const string& value){
    size_t end=0;
    int n=std::stoi(value,&end);
    require(end==value.size(),"invalid integer for "+flag);
    return n;
}
static double realOption(const string& flag,const string& value){
    size_t end=0;
    double n=std::stod(value,&end);
    require(end==value.size()&&std::isfinite(n),"invalid number for "+flag);
    return n;
}
int run(int argc,const char*const* argv,cudaStream_t s,const std::filesystem::path& root,RvtResultV1* result){
    const auto work=root/"work";
    int steps=20,warm=3,batch=1,initialScale=8,interval=128,workspaceMiB=256;
    int accum=1;
    bool recompute=false,pool=false;
    string mode;
#ifdef RVT_SCALER_REFERENCE
    int referenceG=0;
#endif
    bool graph=false,compact=false,compactDisc=true;
    double lr=5e-5;
    string prefix="native",dataset,resume,checkpoint,precision="FP32";
    for(int i=0;i<argc;i+=2){
        require(i+1<argc,"need argument");
        string flag=argv[i],value=argv[i+1];
        if(flag=="--steps")steps=integerOption(flag,value);
        else if(flag=="--batch")batch=integerOption(flag,value);
        else if(flag=="--accum")accum=integerOption(flag,value);
        else if(flag=="--activation-checkpoint"){require(value=="0"||value=="1","invalid checkpoint flag");recompute=value=="1";}
        else if(flag=="--pool-opt"){require(value=="0"||value=="1","invalid pool flag");pool=value=="1";}
        else if(flag=="--precision")precision=value;
        else if(flag=="--scale-mode")mode=value;
        else if(flag=="--initial-scale")initialScale=integerOption(flag,value);
#ifdef RVT_SCALER_REFERENCE
        else if(flag=="--ref-g-scale")referenceG=integerOption(flag,value);
#endif
        else if(flag=="--growth-interval")interval=integerOption(flag,value);
        else if(flag=="--workspace-mib")workspaceMiB=integerOption(flag,value);
        else if(flag=="--compact-disc"){require(value=="0"||value=="1","expected 0 or 1");compactDisc=value=="1";}
        else if(flag=="--compact"){require(value=="0"||value=="1","invalid --compact");compact=value=="1";}
        else if(flag=="--warmup")warm=integerOption(flag,value);
        else if(flag=="--prefix")prefix=value;
        else if(flag=="--dataset")dataset=value;
        else if(flag=="--lr")lr=realOption(flag,value);
        else if(flag=="--resume")resume=value;
        else if(flag=="--save-state")checkpoint=value;
        else if(flag=="--graph") {require(value=="0"||value=="1","invalid --graph");graph=value=="1";}
        else throw std::runtime_error("unknown arg "+flag);
    }
    require(steps>=1&&steps<=100000&&warm>=1&&warm<=1000,"steps 1..100000 and warmup 1..1000");
    require(!prefix.empty()&&prefix.size()<=40&&prefix.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_-")==string::npos
        &&prefix!="torch"&&prefix!="input"&&prefix!="init","invalid prefix");
    require(lr>=1e-6&&lr<=1e-3,"learning rate out of range");
    require(batch>=1&&batch<=96,"--batch must be between 1 and 96");
    require(accum>=1 && accum<=4096/batch,"invalid accumulation count or effective batch >4096");
    if(mode.empty())mode=precision=="FP16"?"auto":"fixed";
    require(mode=="auto"||mode=="fixed","--scale-mode expects auto or fixed");
    bool automatic=mode=="auto",guarded=automatic||accum>1;
    require(interval>=1&&interval<=1000000,"invalid growth interval");
    require(workspaceMiB>=1&&workspaceMiB<=1024,"--workspace-mib must be in 1..1024");
    require(initialScale>=1&&initialScale<=65536&&!(initialScale&(initialScale-1)),"initial scale must be a power of 2 in 1..65536");
    require((automatic&&precision=="FP16")||initialScale==8,"custom initial scale requires FP16 auto");
    if(precision!="FP16")initialScale=1;
    ResumeOptions opts{batch,precision=="FP32"?0:precision=="FP16"?1:2,int(automatic),automatic?interval:0,initialScale,0,accum};
    train_scale::State scaler(s,guarded,automatic&&precision=="FP16",initialScale,interval);
    auto initial=readFile(work/"init.bin");
    std::filesystem::create_directories(root/"results");
    require(precision=="FP32"||precision=="FP16"||precision=="BF16","expected FP32, FP16 or BF16");
    ConvBackend backend(s,precision=="FP32"?0:precision=="FP16"?train_conv::fp16:train_conv::bf16);
    backend.api->controller=scaler.gpu;
    backend.api->limit=size_t(workspaceMiB)<<20;
    mel::Mel spec(s,batch);
    Tape a(s,backend,batch);
    a.activationCheckpoint=recompute;
    a.poolOptimize=pool;
    a.compactCritic=compactDisc;
    a.packedSigns=precision!="FP32";
    Group gen(a,initial,"g."),disc(a,initial,"d.");
    micro_batch::Buffer buffer(s,accum,std::max(gen.count,disc.count));
    Dataset inputs(a,dataset,work);
    auto enc=rvenc::encode(a);
    a.planning=true;
    T audio=decode(a,enc.z,enc.speaker);
    a.finishPlan(audio);
    T ymel=spec.build(a,audio);
    int e=a.mark();
    T dl=loss::zero(a);
    loss::discriminate(a,a.detach(audio),true,dl);
    int d=a.mark();
    T ml=loss::zero(a),fm=loss::zero(a),adv=loss::zero(a);
    loss::error(a,ml,ymel,a.input("target"),45.f);
    loss::discriminate(a,audio,false,adv,fm);
    int g=a.mark();
    backend.reserve();
    std::cout<<precision<<" mixed convolution calls "<<backend.api->eligible<<"/"<<backend.api->total<<std::endl;
    float* trace=a.vals.take(6*std::max(steps,warm));
    auto index=reinterpret_cast<int*>(a.vals.take(1));
    cu(cudaMemsetAsync(index,0,4,s));
    auto bytes=a.vals.bytes()+a.grads.bytes()+a.reversePool.bytes()+a.discVals.bytes()+a.discGrads.bytes()+16ull*(gen.count+disc.count)+backend.api->required+inputs.data.bytes();
    bytes+=buffer.bytes;
    std::cout<<"G forward/backward "<<a.vals.bytes()/1048576<<" / "<<a.grads.bytes()/1048576
        <<" + "<<a.reversePool.bytes()/1048576<<" MiB, D forward/backward "<<a.discVals.bytes()/1048576<<" / "<<a.discGrads.bytes()/1048576<<" MiB"<<std::endl;
    std::cout<<"ops "<<g<<" tensor pools + conv workspace "<<bytes/(1<<20)<<" MiB"<<std::endl;
    auto forward=[&]{
        a.grads.clear(s);gen.zero();
        seed<<<1,1,0,s>>>(enc.kl->g);
        a.fwd(0,e);
    };
    auto critic=[&]{
        disc.zero();forward();
        a.fwd(e,d);a.bwd(e,d);
        if(guarded)scaler.scan(disc.grad,disc.count,dl->x);
    };
    auto generator=[&]{
        a.fwd(d,g);a.bwd(d,g);a.bwd(0,e);
        if(guarded)scaler.scan(gen.grad,gen.count,ml->x,enc.kl->x,fm->x,adv->x);
    };
    auto record=[&]{
        logLoss<<<1,1,0,s>>>(trace,index,dl->x,ml->x,enc.kl->x,fm->x,adv->x);
        cu(cudaGetLastError());
    };
    auto step=[&]{critic();disc.update(lr);generator();gen.update(lr);record();};
    const char* keys[]={"d_loss","mel","kl","fm","adv","g_loss"};
    int completed=0;
    auto save=[&](int local,bool first){
        float row[6];cu(cudaMemcpy(row,trace+(local-1)*6,24,cudaMemcpyDeviceToHost));
        std::cout<<completed+local<<" G "<<row[5]<<" D "<<row[0]<<" mel "<<row[1]<<" kl "<<row[2]<<std::endl;
        auto path=[&](string suffix){return work/(prefix+suffix);};
        if(compact){
            if(first)return;
            Output file(path(".bin"));
            for(auto& entry:gen.ranges){
                auto& key=initial.at(entry.second).key;
                if(key.find("g.enc_q.")!=0)file.save(key,entry.first);
            }
            return;
        }
        Output file(path(std::to_string(completed+local)+".bin"));
        for(int i=0;i<6;i++){
            require(std::isfinite(row[i]),"nonfinite loss");
            file.raw(keys[i],1,1,1,1,&row[i]);
        }
        file.save("audio",audio);gen.save(file,initial,false);disc.save(file,initial,false);
        if(first){
            Output grad(path("_grad.bin"));gen.save(grad,initial,true);disc.save(grad,initial,true);
            Output debug(path("_debug.bin"));
            debug.save("z",enc.z);debug.save("generated_mel",ymel);
            debug.save("audio_grad",audio,true);debug.save("generated_mel_grad",ymel,true);
        }
    };
    train_scale::Graph full,dGraph,gGraph,replayGraph;
    auto launch=[&](int logical){
        if(accum==1)inputs.select(logical);
        auto selectMicro=[&](int micro){inputs.select(int64_t(logical)*accum+micro);};
#ifdef RVT_SCALER_REFERENCE
        // Independent one-step oracle. No graphs, retries or growth. Test binary only.
        require(accum==1 && steps==1 && warm==1 && !graph && guarded && precision=="FP16" &&
                referenceG>=1 && referenceG<=65536 && !(referenceG&(referenceG-1)), "invalid reference run");
        scaler.reset(initialScale);
        scaler.begin();critic();
        require(scaler.accepted(true),"reference D overflow");
        disc.update(lr);
        scaler.reset(referenceG);
        scaler.begin();generator();
        require(scaler.accepted(false),"reference G overflow");
        gen.update(lr);record();
#else
        if(accum>1){
            const int before=scaler.retries;
            // Average D over all microbatches before committing it. If any
            // microbatch overflows, discard that entire phase and replay.
            do{
                scaler.begin();
                for(int k=0;k<accum;++k){
                    selectMicro(k);
                    dGraph.run(s,critic);
                    buffer.merge(disc,k,dl->x);
                }
                scaler.scan(disc.grad,disc.count,dl->x);
            }while(!scaler.accepted(true));
            disc.update(lr);
            // The final D pass already produced this G forward tape. Consume
            // it first, then regenerate the others with exactly the same noise.
            bool retry=false;
            do{
                scaler.begin();
                for(int k=0;k<accum;++k){
                    if(k||retry){
                        selectMicro(accum-1-k);
                        replayGraph.run(s,forward);
                    }
                    gGraph.run(s,generator);
                    buffer.merge(gen,k,ml->x,enc.kl->x,fm->x,adv->x);
                }
                scaler.scan(gen.grad,gen.count,ml->x,enc.kl->x,fm->x,adv->x);
                retry=!scaler.accepted(false);
            }while(retry);
            gen.update(lr);record();
            scaler.complete(before!=scaler.retries);
        }else if(!guarded)full.run(s,step);
        else{
            const int before=scaler.retries;
            do{
                scaler.begin();dGraph.run(s,critic);
            }while(!scaler.accepted(true));
            disc.update(lr);
            // D is now committed. For a failed G backward, reconstruct its
            // inputs and tape using unchanged G, the same batch and noise.
            bool retry=false;
            do{
                scaler.begin();
                if(retry)forward();
                gGraph.run(s,generator);
                retry=!scaler.accepted(false);
            }while(retry);
            gen.update(lr);record();
            scaler.complete(before!=scaler.retries);
        }
#endif
        cu(cudaStreamSynchronize(s));
    };
    if(graph){
        launch(0);gen.reset(initial);disc.reset(initial);scaler.reset(initialScale);
        if(accum>1)replayGraph.capture(s,forward);
        if(guarded){dGraph.capture(s,critic);gGraph.capture(s,generator);}
        else full.capture(s,step);
    }
    cu(cudaMemsetAsync(index,0,4,s));
    for(int i=0;i<warm;i++){launch(i);if(!i&&resume.empty())save(1,true);}
    if(resume.empty()){gen.reset(initial);disc.reset(initial);}
    else completed=loadState(root/std::filesystem::u8path(resume),gen,disc,initial,opts);
    scaler.reset(opts.scale,opts.good);
    require(completed>=0&&completed<=1000000000-steps,"invalid resume step");
    cu(cudaMemsetAsync(index,0,4,s));
    cu(cudaStreamSynchronize(s));
    vector<double> times(steps);
    vector<int> scales(steps);
    barrier("READY");
    for(int i=0;i<steps;i++){
        auto t0=Clock::now();
        launch(completed+i);
        scales[i]=scaler.factor;
        times[i]=std::chrono::duration<double,std::milli>(Clock::now()-t0).count();
    }
    barrier("RESULT");
    require(train_resume::step(gen)==completed+steps && train_resume::step(disc)==completed+steps,
            "optimizer update count mismatch");
    vector<float> values(steps*6);
    cu(cudaMemcpy(values.data(),trace,values.size()*4,cudaMemcpyDeviceToHost));
    for(size_t i=0;i<values.size();++i)
        if(!std::isfinite(values[i]))throw std::runtime_error("nonfinite "+string(keys[i%6])+" at step "+std::to_string(1+i/6));
    save(steps,false);
    opts.scale=scaler.factor;opts.good=scaler.good;
    if(!checkpoint.empty())saveState(root/std::filesystem::u8path(checkpoint),gen,disc,initial,completed+steps,opts);
    double avg=0;
    std::ofstream out(root/"results"/(prefix+".json"));
    out.exceptions(std::ios::failbit|std::ios::badbit);
    out<<std::setprecision(10)<<"{\"steps\":"<<steps<<",\"warmup\":"<<warm<<",\"graph\":"<<(graph?"true":"false")
       <<",\"batch\":"<<batch<<",\"processed_clips\":"<<steps*batch*accum
       <<",\"accum\":"<<accum<<",\"effective_batch\":"<<batch*accum<<",\"accumulator_mib\":"<<buffer.bytes/1048576.
       <<",\"activation_checkpoint\":"<<(recompute?"true":"false")<<",\"pool_opt\":"<<(pool?"true":"false")
       <<",\"checkpoint_segments\":"<<a.checkpointSegments<<",\"checkpoint_logical_mib\":"<<a.checkpointLogicalBytes/1048576.
       <<",\"checkpoint_pool_mib\":"<<a.checkpointPoolBytes/1048576.<<",\"pool_shared_mib\":"<<a.poolSharedBytes/1048576.
       <<",\"dataset\":\""<<(dataset.empty()?"fixed":dataset)<<"\",\"clips\":"<<inputs.count
       <<",\"lr\":"<<lr<<",\"resumed_from\":"<<completed<<",\"explicit_mib\":"<<(bytes+backend.api->castElements*2)/1048576.
       <<",\"precision\":\""<<precision<<"\",\"mixed_conv_calls\":"<<backend.api->eligible
       <<",\"compact_disc\":"<<(compactDisc?"true":"false")
       <<",\"workspace_limit_mib\":"<<workspaceMiB<<",\"workspace_mib\":"<<backend.api->required/1048576.
       <<",\"conv_fallbacks\":"<<backend.api->fallback<<",\"optimizer_steps_each\":"<<completed+steps
       <<",\"scale_mode\":\""<<mode<<"\",\"conv_scale\":"<<scaler.start<<",\"final_scale\":"<<scaler.factor
       <<",\"scale_retries\":"<<scaler.retries<<",\"d_retries\":"<<scaler.dRetries<<",\"g_retries\":"<<scaler.gRetries
       <<",\"scale_growths\":"<<scaler.growths<<",\"growth_interval\":"<<opts.interval<<",\"scale_good\":"<<scaler.good
       <<",\"scale_after_step\":[";
    for(int i=0;i<steps;++i)out<<(i?",":"")<<scales[i];
    out<<"],\"tf32\":false,\"step_ms\":[";
    for(int i=0;i<steps;i++){out<<(i?",":"")<<times[i];avg+=times[i]/steps;}
    std::sort(times.begin(),times.end());
    auto pct=[&](double p){double x=p*(steps-1);int j=int(x);return times[j]+(x-j)*(times[std::min(j+1,steps-1)]-times[j]);};
    out<<"],\"mean_ms\":"<<avg<<",\"p50\":"<<pct(.5)<<",\"p95\":"<<pct(.95)<<",\"steps_per_sec\":"<<1000/avg<<",\"clips_per_sec\":"<<1000.*batch*accum/avg<<",\"losses\":[";
    for(int i=0;i<steps;i++){
        out<<(i?",{":"{");
        for(int k=0;k<6;k++){
            require(std::isfinite(values[6*i+k]),"nonfinite trace");
            out<<(k?",\"":"\"")<<keys[k]<<"\":"<<values[6*i+k];
        }
        out<<"}";
    }
    out<<"]}\n";
    out.close();
    if(result)*result=RvtResultV1{batch,steps,completed,scaler.start,scaler.factor,scaler.retries,
                                  avg,1000.*batch*accum/avg,values.back(),values[values.size()-6]};
    std::cout<<"Mean "<<avg<<" ms, p50 "<<pct(.5)<<" p95 "<<pct(.95)<<std::endl;
    return 0;
}
struct TrainingStream {
    cudaStream_t value=nullptr;
    TrainingStream(){cu(cudaStreamCreateWithFlags(&value,cudaStreamNonBlocking));}
    ~TrainingStream(){if(value)cudaStreamDestroy(value);}
};
#ifdef RVT_BUILD_DLL
#include "ops_conv.cuh"
#include "ops_adam.cuh"
#include "ops_tensor.cuh"
#include "ops_device.cuh"
extern "C" RVT_API int rvt_train_v1(const char* root,int argc,const char*const* argv,
                                    RvtResultV1* result,char* error,uint32_t len){
    auto fail=[&](const char* message){
        if(error&&len){
            size_t n=std::min(std::strlen(message),size_t(len)-1);
            std::memcpy(error,message,n);error[n]=0;
        }
        return 1;
    };
    try{
        if(error&&len)*error=0;
        if(result)*result={};
        require(root&&*root&&result&&argv&&argc>0&&argc<=64&&argc%2==0,"expected workspace, option pairs and result");
        bool named=false;
        for(int i=0;i<argc;i++){
            require(argv[i]!=nullptr,"null argument");
            if(!(i&1)&&!std::strcmp(argv[i],"--prefix"))named=true;
        }
        require(named,"library callers must supply --prefix");
        static std::mutex jobs;
        std::unique_lock<std::mutex> lock(jobs,std::try_to_lock);
        require(lock.owns_lock(),"a training job is already running");
        TrainingStream stream;
        return run(argc,argv,stream.value,std::filesystem::absolute(std::filesystem::u8path(root)),result);
    }catch(const std::exception& e){return fail(e.what());}
    catch(...){return fail("unknown native training failure");}
}
#else
int main(int argc,char** argv){
    try{
        cu(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));
        TrainingStream stream;
        return run(argc-1,argv+1,stream.value,std::filesystem::current_path(),nullptr);
    }catch(const std::exception& e){std::cerr<<"train: "<<e.what()<<std::endl;return 1;}
}
#endif
