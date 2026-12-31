#include "tensor_api.h"
#include <stdio.h>

int main(void) {
    const RvtMatmulV1 cfg = {1, 1, 2, 0, 1};
    const float x[] = {1, 2}, w[] = {3, 4}, dy[] = {1};
    float y[1], dx[2], dw[2];
    char error[512];
    RvtMatmulBuffersV1 buffers = {x, w, dy, y, dx, dw, 2, 2, 1};
    if (rvt_matmul_v1(&cfg, &buffers, error, sizeof error)) {
        fprintf(stderr, "%s\n", error);
        return 1;
    }
    printf("y=%g dx=[%g,%g] dw=[%g,%g]\n", y[0], dx[0], dx[1], dw[0], dw[1]);
    return y[0] != 11 || dx[0] != 3 || dx[1] != 4 || dw[0] != 1 || dw[1] != 2;
}
