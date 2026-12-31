/* Link this C11 client against the same DLL import library as train_api.h. */
#include "adam_api.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

#define CHECK(test) do { if (!(test)) { \
    fprintf(stderr, "AdamW test failed at line %d (%s), %s\n", __LINE__, #test, error); \
    goto failed; \
} } while (0)

int main(void) {
    enum { N = 263 }; /* Also check the partial last CUDA block. */
    RvtAdamV1* h = NULL;
    char error[256] = {0};
    float original[N], grad[N], result[3][N], backup[3][N];
    double x[N], m[N] = {0}, v[N] = {0}, max_error = 0;
    uint32_t step = 999;
    int i, t;
    for (i = 0; i < N; ++i) {
        original[i] = (float)(i - 133) / 128.0f;
        x[i] = original[i];
    }
    CHECK(rvt_adam_create_v1(original, 0, &h, error, sizeof error) != 0 && !h);
    CHECK(rvt_adam_create_v1(original, UINT32_MAX, &h, error, sizeof error) != 0 && !h);
    original[N-1] = INFINITY;
    CHECK(rvt_adam_create_v1(original, N, &h, error, sizeof error) != 0 && !h);
    original[N-1] = (float)x[N-1];
    CHECK(rvt_adam_create_v1(original, N, &h, error, sizeof error) == 0 && h);
    CHECK(rvt_adam_read_v1(h, result[0], result[1], result[2], N, &step, error, sizeof error) == 0);
    CHECK(step == 0 && memcmp(original, result[0], sizeof original) == 0);
    for (i = 0; i < N; ++i) CHECK(result[1][i] == 0 && result[2][i] == 0);

    for (t = 1; t <= 3; ++t) {
        double lr = .00025 * t;
        for (i = 0; i < N; ++i)
            grad[i] = i ? (float)(((i * (t + 3) + 17 * t) % 53) - 26) / 32.0f : 0.0f;
        CHECK(rvt_adam_step_v1(h, grad, N, lr, error, sizeof error) == 0);
        CHECK(rvt_adam_read_v1(h, result[0], result[1], result[2], N, &step, error, sizeof error) == 0);
        CHECK(step == (uint32_t)t);
        for (i = 0; i < N; ++i) {
            double g = grad[i], err;
            m[i] = .8 * m[i] + .2 * g;
            v[i] = .99 * v[i] + .01 * g * g;
            x[i] = x[i] * (1. - lr * .01) - lr * (m[i] / (1. - pow(.8, t)))
                 / (sqrt(v[i] / (1. - pow(.99, t))) + 1.e-9);
            err = fabs(x[i] - result[0][i]);
            if (err > max_error) max_error = err;
            CHECK(err < 1.e-6 && fabs(m[i] - result[1][i]) < 1.e-6 &&
                  fabs(v[i] - result[2][i]) < 1.e-7);
        }
        if (t == 1) {
            memcpy(backup, result, sizeof backup);
            CHECK(rvt_adam_step_v1(h, grad, N - 1, lr, error, sizeof error) != 0);
            CHECK(rvt_adam_step_v1(h, grad, N, NAN, error, sizeof error) != 0);
            grad[N - 1] = INFINITY;
            CHECK(rvt_adam_step_v1(h, grad, N, lr, error, sizeof error) != 0);
            grad[N - 1] = NAN;
            CHECK(rvt_adam_step_v1(h, grad, N, lr, error, sizeof error) != 0 && error[0]);
            CHECK(rvt_adam_read_v1(h, result[0], result[1], result[2], N, &step, error, sizeof error) == 0);
            CHECK(step == 1 && memcmp(result, backup, sizeof result) == 0);
        }
    }
    CHECK(rvt_adam_read_v1(h, result[0], NULL, NULL, N, NULL, NULL, 0) == 0);
    CHECK(rvt_adam_destroy_v1(&h, error, sizeof error) == 0 && !h);
    CHECK(rvt_adam_destroy_v1(&h, error, sizeof error) == 0);
    printf("AdamW passed, 3 updates, %d weights, max abs error %.9g, rejected updates unchanged\n", N, max_error);
    return 0;
failed:
    if (h) rvt_adam_destroy_v1(&h, NULL, 0);
    return 1;
}
