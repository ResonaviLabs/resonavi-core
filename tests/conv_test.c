/* Standalone C11 consumer. Link against the native training DLL import library.
   Only the implementation under test uses CUDA. Reference is scalar C. */
#include "ops_api.h"
#include <math.h>
#include <stdio.h>

enum { CAP=4096, DX=1, DW=2, DB=4 };
typedef struct Data { float y[CAP],dx[CAP],dw[CAP],db[CAP]; } Data;
static float maxerr(const float *v,const float *ref,uint64_t n){
    float e=0;
    for(uint64_t i=0;i<n;i++){
        float diff=fabsf(v[i]-ref[i]);
        if(!isfinite(diff))return INFINITY;
        if(diff>e)e=diff;
    }
    return e;
}
static int test(RvtConv1dV1 a,int expected_h,int actual,int use_bias,int grads){
    RvtConvShapeV1 s;
    char error[512];
    if(rvt_conv1d_shape_v1(&a,&s,error,sizeof error)){puts(error);return 1;}
    int ci=a.in_channels,co=a.out_channels,l=a.length,h=s.output_length;
    int ig=ci/a.groups,og=co/a.groups;
    if(h!=expected_h||s.actual_precision!=actual||
       s.x_count!=(uint64_t)a.batch*ci*l||s.w_count!=(uint64_t)co*ig*a.kernel||
       s.y_count!=(uint64_t)a.batch*co*h||s.b_count!=(uint64_t)co||
       s.x_count>CAP||s.w_count>CAP||s.b_count>CAP||s.y_count>CAP){
        puts("invalid output shape or precision");return 1;
    }
    float x[CAP],weight[CAP],bias[CAP],dy[CAP];
    Data got={0},ref={0};
    for(uint64_t i=0;i<s.x_count;i++)x[i]=((int)(i*17%23)-11)/64.f;
    for(uint64_t i=0;i<s.w_count;i++)weight[i]=((int)(i*31%19)-9)/64.f;
    for(uint64_t i=0;i<s.y_count;i++)dy[i]=((int)(i*5%17)-8)/64.f;
    for(int i=0;i<co;i++)bias[i]=use_bias?(i-2)/128.f:0.f;
    for(int n=0;n<a.batch;n++)for(int o=0;o<co;o++){
        for(int t=0;t<h;t++){
            int k=(n*co+o)*h+t;
            ref.y[k]=bias[o];
            ref.db[o]+=dy[k];
        }
        for(int c=0;c<ci;c++)if(c/ig==o/og)
        for(int t=0;t<(a.transpose?l:h);t++)for(int k=0;k<a.kernel;k++){
            int shifted=t*a.stride-a.padding+k*a.dilation;
            if(shifted<0||shifted>=(a.transpose?h:l))continue;
            int i=(n*ci+c)*l+(a.transpose?t:shifted);
            int j=(n*co+o)*h+(a.transpose?shifted:t);
            int w=(a.transpose?c*og+o%og:o*ig+c%ig)*a.kernel+k;
            ref.y[j]+=x[i]*weight[w];
            ref.dx[i]+=dy[j]*weight[w];
            ref.dw[w]+=dy[j]*x[i];
        }
    }
    RvtConvBuffersV1 b={x,weight,use_bias?bias:NULL,grads?dy:NULL,got.y,
                         grads&DX?got.dx:NULL,grads&DW?got.dw:NULL,grads&DB?got.db:NULL,
                         s.x_count,s.w_count,use_bias?s.b_count:0,s.y_count};
    b.y_count--;
    if(!rvt_conv1d_v1(&a,&b,error,sizeof error)||!error[0])return 1;
    b.y_count++;
    if(rvt_conv1d_v1(&a,&b,error,sizeof error)){puts(error);return 1;}
    float ey=maxerr(b.y,ref.y,s.y_count),ex=b.dx?maxerr(b.dx,ref.dx,s.x_count):0;
    float ew=b.dw?maxerr(b.dw,ref.dw,s.w_count):0,eb=b.db?maxerr(b.db,ref.db,s.b_count):0;
    float tol=actual==RVT_CONV_BF16?0.002f:actual==RVT_CONV_FP16?0.0003f:1e-6f;
    printf("tr=%d groups=%d precision=%d->%d grads=%d maxabs y=%g dx=%g dw=%g db=%g\n",
           a.transpose,a.groups,a.precision,actual,grads,ey,ex,ew,eb);
    return ey>tol||ex>tol||ew>tol||eb>1e-6f;
}
int main(void){
    RvtConvShapeV1 s;
    char msg[2]={0,1};
    RvtConv1dV1 a={2,4,17,6,3,2,2,2,3,0,0};
    if(!rvt_conv1d_shape_v1(&a,&s,msg,sizeof msg)||!msg[0]||msg[1])return 1;
    a.groups=2;
    int fail=test(a,9,0,1,7);
    a.transpose=1;a.precision=1;
    fail+=test(a,33,0,1,7);
    a=(RvtConv1dV1){2,3,9,5,3,1,1,1,1,0,2};
    fail+=test(a,9,0,0,0);
    fail+=test(a,9,0,0,DW);
    fail+=test(a,9,0,1,DB);
    a=(RvtConv1dV1){2,8,12,16,3,1,1,1,1,0,1};
    fail+=test(a,12,1,1,7);
    a.transpose=1;a.stride=2;a.precision=2;
    fail+=test(a,23,2,1,7);
    fail+=test(a,23,2,0,DX);
    puts(fail?"FAIL":"PASS");
    return fail!=0;
}
