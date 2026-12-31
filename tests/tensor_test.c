// C11 numerical and argument checks. Compile as C++17 to also exercise tensor.hpp.
#include "tensor_api.h"
#include <math.h>
#include <stdio.h>
#ifdef __cplusplus
#include "tensor.hpp"
#endif

static char error[512];
static double worst;
#define ASSERT_RVT(ok) do { if (!(ok)) { \
    fprintf(stderr, "tensor_test line %d: %s (%s)\n", __LINE__, #ok, error); \
    return 1; \
} } while (0)

static int near_value(float y, double reference) {
    const double delta = fabs(y-reference);
    if (delta > worst) worst = delta;
    return isfinite(y) && delta <= 3.e-6*(1.+fabs(reference));
}

static int matmul_check(int tx, int tw, int gradients) {
    enum { M=3,N=5,K=7 };
    float x[M*K], w[K*N], dy[M*N], y[M*N], dx[M*K], dw[K*N];
    double ref[M*N]={0}, rx[M*K]={0}, rw[K*N]={0};
    for (int i=0;i<M*K;++i) x[i]=((7*i+3)%13-6)*.17f;
    for (int i=0;i<K*N;++i) w[i]=((5*i+2)%17-8)*.18f;
    for (int i=0;i<M*N;++i) dy[i]=((3*i+8)%11-5)*.21f;
    for (int i=0;i<M;++i) for (int j=0;j<N;++j) for (int a=0;a<K;++a) {
        int xi=tx?a*M+i:i*K+a, wi=tw?j*K+a:a*N+j, yi=i*N+j;
        ref[yi]+=(double)x[xi]*w[wi];
        rx[xi]+=(double)dy[yi]*w[wi];
        rw[wi]+=(double)dy[yi]*x[xi];
    }
    RvtMatmulV1 config={M,N,K,tx,tw};
    RvtMatmulBuffersV1 buffers={x,w,gradients?dy:NULL,y,
                                (gradients&1)?dx:NULL,(gradients&2)?dw:NULL,M*K,K*N,M*N};
    ASSERT_RVT(!rvt_matmul_v1(&config,&buffers,error,sizeof(error)));
    for (int i=0;i<M*N;++i) ASSERT_RVT(near_value(y[i],ref[i]));
    if (gradients&1) for (int i=0;i<M*K;++i) ASSERT_RVT(near_value(dx[i],rx[i]));
    if (gradients&2) for (int i=0;i<K*N;++i) ASSERT_RVT(near_value(dw[i],rw[i]));
    return 0;
}

static int activation_check(int kind, int backward) {
    enum { N=519 };
    float x[N], dy[N], y[N], dx[N];
    const float slope=.12f;
    for (int i=0;i<N;++i) {
        x[i]=(i-N/2)/16.f;
        dy[i]=((7*i)%13-6)/4.f;
    }
    x[0]=-100.f; x[N-1]=100.f;
    ASSERT_RVT(!rvt_activation_v1(kind,slope,N,x,backward?dy:NULL,y,backward?dx:NULL,
                                   error,sizeof(error)));
    for (int i=0;i<N;++i) {
        const double t=x[i], s=1./(1.+exp(-t)), ds=s*(1.-s);
        double f,g;
        switch (kind) {
            case RVT_ACT_RELU:
            case RVT_ACT_LEAKY_RELU:
                g=t>0 ? 1. : (kind==RVT_ACT_RELU ? 0. : slope); f=g*t; break;
            case RVT_ACT_GELU: {
                const double cdf=.5*(1.+erf(t/sqrt(2.)));
                f=t*cdf; g=cdf+t*exp(-.5*t*t)/sqrt(6.283185307179586); break;
            }
            case RVT_ACT_TANH: f=tanh(t); g=1.-f*f; break;
            case RVT_ACT_SILU: f=t*s; g=s+t*ds; break;
            default: f=s; g=ds;
        }
        ASSERT_RVT(near_value(y[i],f));
        if (backward) ASSERT_RVT(near_value(dx[i],dy[i]*g));
    }
    return 0;
}

static int rejected_check(void) {
    float x=1.f,y=0.f;
    RvtMatmulV1 c={1,1,1,0,0};
    RvtMatmulBuffersV1 b={&x,&x,NULL,&y,NULL,NULL,1,1,0};
    ASSERT_RVT(rvt_matmul_v1(&c,&b,error,sizeof(error)) && error[0]);
    b.y_count=1; b.dy=&x;
    ASSERT_RVT(rvt_matmul_v1(&c,&b,error,sizeof(error)));
    b.dy=NULL; c.transpose_w=2;
    ASSERT_RVT(rvt_matmul_v1(&c,&b,error,sizeof(error)));
    c.transpose_w=1; c.k=INT32_MAX;
    ASSERT_RVT(rvt_matmul_v1(&c,&b,error,sizeof(error)));
    ASSERT_RVT(rvt_activation_v1(-1,0,1,&x,NULL,&y,NULL,error,sizeof(error)));
    ASSERT_RVT(rvt_activation_v1(RVT_ACT_RELU,0,1,&x,&x,&y,NULL,error,sizeof(error)));
    x=NAN;
    ASSERT_RVT(rvt_activation_v1(RVT_ACT_RELU,0,1,&x,NULL,&y,NULL,error,1) && error[0]==0);
    return 0;
}

int main(void) {
    ASSERT_RVT(!rejected_check());
    for (int tx=0;tx<=1;++tx) for (int tw=0;tw<=1;++tw)
        for (int mask=0;mask<4;++mask) ASSERT_RVT(!matmul_check(tx,tw,mask));
    printf("FP32 matmul, 16 cases, max abs %.9g\n",worst);
    worst=0;
    for (int kind=RVT_ACT_RELU;kind<=RVT_ACT_SIGMOID;++kind)
        for (int back=0;back<=1;++back) ASSERT_RVT(!activation_check(kind,back));
    printf("Activations, 12 cases, max abs %.9g\n",worst);
#ifdef __cplusplus
    auto m=resonavi::matmul({1,1,2,0,1},{1,2},{3,4},{1});
    auto a=resonavi::activation(RVT_ACT_RELU,m.y,{1});
    ASSERT_RVT(a.y[0]==11 && a.dx[0]==1 && m.dx[1]==4 && m.dw[1]==2);
    printf("C++17 tensor wrappers passed\n");
#endif
    return 0;
}
