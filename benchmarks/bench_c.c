// Same blocked projected Gauss-Seidel recurrence, worker count and FMA as Rust.
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <time.h>

enum { N = 36, B = 24, BLOCKS = 4*N*N/B, WORKERS = 12 };
typedef double Block[N][B];
static Block demand[BLOCKS], capacity[BLOCKS], output[BLOCKS];
static double a[N][N];

static void *solve(void *arg) {
    int start = *(int *)arg;
    for (int b = start; b < start + BLOCKS/WORKERS; ++b) {
        for (int step = 0; step < 32; ++step) {
            for (int i = 0; i < N; ++i) {
                double orders[B];
                for (int j = 0; j < B; ++j) orders[j] = demand[b][i][j];
                for (int k = 0; k < N; ++k)
                    for (int j = 0; j < B; ++j)
                        orders[j] = fma(a[i][k], output[b][k][j], orders[j]);
                for (int j = 0; j < B; ++j)
                    output[b][i][j] = orders[j] < capacity[b][i][j] ? orders[j] : capacity[b][i][j];
            }
        }
    }
    return NULL;
}

int main(void) {
    if (!fread(a, sizeof a, 1, stdin) || !fread(demand, sizeof demand, 1, stdin)
        || !fread(capacity, sizeof capacity, 1, stdin)) return 1;
    for (int run = 0; run < 10; ++run) {
        for (int b = 0; b < BLOCKS; ++b)
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < B; ++j) output[b][i][j] = 0;
        struct timespec start, end;
        pthread_t workers[WORKERS];
        int offsets[WORKERS];
        clock_gettime(CLOCK_MONOTONIC, &start);
        for (int i = 0; i < WORKERS; ++i) {
            offsets[i] = i*(BLOCKS/WORKERS);
            if (pthread_create(&workers[i], NULL, solve, &offsets[i])) return 2;
        }
        for (int i = 0; i < WORKERS; ++i)
            if (pthread_join(workers[i], NULL)) return 3;
        clock_gettime(CLOCK_MONOTONIC, &end);
        if (run) fprintf(stderr, "%.9f\n", (end.tv_sec-start.tv_sec)*1000.0+(end.tv_nsec-start.tv_nsec)*1e-6);
    }
    return fwrite(output, sizeof output, 1, stdout) != 1;
}
