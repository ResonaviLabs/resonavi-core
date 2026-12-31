// Pass a fresh synthetic fixture directory. No project-specific input is required.
#include "train_api.h"
#include <stdio.h>
#include <math.h>
#include <string.h>

static int rejects_malformed_numbers(const char* root){
    static const struct {const char *flag,*value;} cases[]={
        {"--batch","1.5"}, {"--steps","2oops"}, {"--accum","2x"},
        {"--warmup","1.2"}, {"--initial-scale","8x"},
        {"--growth-interval","128a"}, {"--workspace-mib","256z"},
        {"--lr","0.00005oops"}, {"--lr","nan"}, {"--lr","inf"}
    };
    const size_t count=sizeof(cases)/sizeof(cases[0]);
    for(size_t i=0;i<count;i++){
        // A final invalid flag prevents accidental training if parsing regresses.
        const char* opts[]={"--prefix","invalid",cases[i].flag,cases[i].value,"--stop-test","1"};
        RvtResultV1 result={0};
        char error[512]={0};
        int rc=rvt_train_v1(root,(int)(sizeof(opts)/sizeof(*opts)),opts,&result,error,sizeof(error));
        if(rc!=1||!strstr(error,cases[i].flag)){
            fprintf(stderr,"Expected rejection of %s %s, got %d (%s)\n",
                    cases[i].flag,cases[i].value,rc,error);
            return 0;
        }
    }
    printf("Rejected %zu malformed numeric training options\n",count);
    return 1;
}

int main(int argc,char** argv){
    if(argc!=2){fprintf(stderr,"usage: trainer_test synthetic/run-NAME\n");return 2;}
    char error[512];
    RvtResultV1 result={0};
    const char* opts[]={"--prefix","librarytest","--precision","FP16",
        "--dataset","mbclips","--batch","2","--steps","2","--warmup","1",
        "--compact","1","--scale-mode","auto","--graph","1","--lr","5e-5"};
    if(!rvt_train_v1(argv[1],1,opts,&result,error,sizeof(error))||!error[0])return 3;
    if(!rejects_malformed_numbers(argv[1]))return 7;
    double loss=0;
    for(int i=0;i<2;i++){
        if(i)opts[1]="libraryrepeat";
        if(rvt_train_v1(argv[1],(int)(sizeof(opts)/sizeof(*opts)),opts,&result,error,sizeof(error))){
            fprintf(stderr,"%s\n",error);return 4;
        }
        if(!isfinite(result.last_d_loss)||!isfinite(result.last_g_loss)||result.steps!=2||
           result.batch!=2||result.scale_start!=8||result.clips_per_sec<=0.0)return 5;
        if(i&&fabs(loss-result.last_g_loss)>1e-4)return 6;
        loss=result.last_g_loss;
        printf("Training API call %d: G %.8f D %.8f scale %d retries %d\n",i+1,
            result.last_g_loss,result.last_d_loss,result.scale_next,result.scale_retries);
    }
    return 0;
}
