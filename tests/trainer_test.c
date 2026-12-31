// Pass a fresh synthetic fixture directory. No project-specific input is required.
#include "train_api.h"
#include <stdio.h>
#include <math.h>
int main(int argc,char** argv){
    if(argc!=2){fprintf(stderr,"usage: trainer_test synthetic/run-NAME\n");return 2;}
    char error[512];
    RvtResultV1 result={0};
    const char* opts[]={"--prefix","librarytest","--precision","FP16",
        "--dataset","mbclips","--batch","2","--steps","2","--warmup","1",
        "--compact","1","--scale-mode","auto","--graph","1"};
    if(!rvt_train_v1(argv[1],1,opts,&result,error,sizeof(error))||!error[0])return 3;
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
