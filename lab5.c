/*
 * Лабораторная работа №5. Высокопроизводительные вычисления.
 * Изучение технологий GPGPU.
 *
 * Та же задача и вариант, что в ЛР1-ЛР4:
 *   Map M1  (табл. 1, B=7, V=5) : M1[i] = (M1[i] / pi)^3
 *   Map M2  (табл. 2, B=8, V=1) : M2[i] = |sin(M2[i] + M2[i-1])|
 *   Merge   (табл. 3, B=6, V=3) : M2[i] = M1[i] * M2[i]
 *   Sort    (табл. 4, B=6, V=3) : пирамидальная сортировка (HeapSort)
 *   Reduce                      : сумма sin(M2[i]) для элементов, у которых
 *                                 целая часть M2[i] / min(M2) чётна
 *
 * Технология GPGPU: OpenMP target offload (методичка допускает OpenMP).
 * Все этапы, кроме Generate, вынесены в target-регионы (на устройство):
 *   - Generate -- на CPU (как требует задание), с независимыми зёрнами;
 *   - Map M1   -- target teams distribute parallel for;
 *   - Map M2   -- target teams distribute parallel for (чтение из копии);
 *   - Merge    -- target teams distribute parallel for;
 *   - Sort     -- target teams distribute parallel for num_teams(2)
 *                 (две половины сортируются двумя командами на устройстве),
 *                 затем слияние половин;
 *   - Reduce   -- два target-цикла с reduction(min) и reduction(+).
 *
 * Примечание о среде: в используемой WSL2 нет доступного устройства
 * offload (нет OpenCL/CUDA/HIP-рантайма), поэтому gcc исполняет
 * target-регионы по host fallback -- на CPU. Вычисления на CPU методичкой
 * допускаются; при наличии GPU-устройства и плагина offload этот же код
 * исполняет target-регионы на устройстве. Время меряется omp_get_wtime.
 *
 * Сборка: gcc -O3 -Wall -Werror -fopenmp -o lab5 lab5.c -lm
 * Запуск: ./lab5 N          -- 100 экспериментов
 *         ./lab5 N verify   -- 5 экспериментов, печатает X на каждой итерации
 * В stderr печатается время по этапам (stage_ms).
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

#define PI 3.14159265358979323846

/* A = Ф*И*О. Используется как граница диапазона на этапе Generate. */
#define GEN_A 784.0

#ifndef EXPERIMENTS
#define EXPERIMENTS 100
#endif
#define VERIFY_EXPERIMENTS 5

/* Равномерное вещественное число из [lo, hi] по заданному зерну. */
static double uniform(unsigned int *seed, double lo, double hi)
{
    double u = (double)rand_r(seed) / (double)RAND_MAX;
    return lo + (hi - lo) * u;
}

/* Детерминированное зерно элемента: не зависит от числа потоков. */
static unsigned int element_seed(unsigned int exp, unsigned int idx, unsigned int tag)
{
    unsigned int x = exp * 2654435761u + idx * 2246822519u + tag;

    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    return x;
}

/* Просеивание вниз и пирамидальная сортировка: вызываются из target-региона,
 * поэтому помечены declare target. */
#pragma omp declare target
static void sift_down(double *a, long long root, long long end)
{
    while (2 * root + 1 <= end) {
        long long child = 2 * root + 1;
        long long swap_to = root;

        if (a[swap_to] < a[child]) {
            swap_to = child;
        }
        if (child + 1 <= end && a[swap_to] < a[child + 1]) {
            swap_to = child + 1;
        }
        if (swap_to == root) {
            return;
        }
        {
            double tmp = a[root];
            a[root] = a[swap_to];
            a[swap_to] = tmp;
        }
        root = swap_to;
    }
}

static void heap_sort(double *a, int n)
{
    long long start, end;

    if (n < 2) {
        return;
    }
    for (start = (long long)(n - 2) / 2; start >= 0; start--) {
        sift_down(a, start, (long long)n - 1);
    }
    for (end = (long long)n - 1; end > 0; end--) {
        double tmp = a[end];
        a[end] = a[0];
        a[0] = tmp;
        sift_down(a, 0, end - 1);
    }
}
#pragma omp end declare target

/* Слияние двух отсортированных половин в out. */
static void merge_sorted(const double *a, int na, const double *b, int nb, double *out)
{
    int i = 0, j = 0, k = 0;

    while (i < na && j < nb) {
        if (a[i] <= b[j]) {
            out[k++] = a[i++];
        } else {
            out[k++] = b[j++];
        }
    }
    while (i < na) {
        out[k++] = a[i++];
    }
    while (j < nb) {
        out[k++] = b[j++];
    }
}

/* Выполняет experiments экспериментов; возвращает сумму X.
 * stage[0..4]: время по этапам (Generate, Map, Merge, Sort, Reduce), с. */
static double run_experiments(int experiments, int verify, int n, int n2,
                              double *m1, double *m2, double *m2_copy, double *m2_tmp,
                              double *stage)
{
    int exp;
    double x_sum = 0.0;
    int nl = n2 / 2;
    int nr = n2 - nl;

    for (exp = 0; exp < experiments; exp++) {
        double ts, mn, x;
        int j, k;

        ts = omp_get_wtime();

        /* --- Generate (CPU): у каждого элемента своё зерно --- */
        #pragma omp parallel for default(none) shared(m1, n, exp)
        for (j = 0; j < n; j++) {
            unsigned int seed = element_seed((unsigned int)exp, (unsigned int)j, 0u);
            m1[j] = uniform(&seed, 1.0, GEN_A);
        }
        #pragma omp parallel for default(none) shared(m2, n2, exp)
        for (j = 0; j < n2; j++) {
            unsigned int seed = element_seed((unsigned int)exp, (unsigned int)j, 0x5bd1e995u);
            m2[j] = uniform(&seed, GEN_A, 10.0 * GEN_A);
        }
        stage[0] += omp_get_wtime() - ts;

        ts = omp_get_wtime();

        /* --- Map M1 (устройство): (x / pi)^3 --- */
        #pragma omp target teams distribute parallel for map(tofrom: m1[0:n])
        for (j = 0; j < n; j++) {
            double t = m1[j] / PI;
            m1[j] = t * t * t;
        }

        /* --- Копия M2 (CPU) и Map M2 (устройство): |sin(x[i] + x[i-1])| --- */
        for (j = 0; j < n2; j++) {
            m2_copy[j] = m2[j];
        }
        #pragma omp target teams distribute parallel for \
            map(to: m2_copy[0:n2]) map(from: m2[0:n2])
        for (j = 0; j < n2; j++) {
            double prev = (j == 0) ? 0.0 : m2_copy[j - 1];
            m2[j] = fabs(sin(m2_copy[j] + prev));
        }
        stage[1] += omp_get_wtime() - ts;

        ts = omp_get_wtime();
        /* --- Merge (устройство): M2[i] = M1[i] * M2[i] --- */
        #pragma omp target teams distribute parallel for \
            map(to: m1[0:n2]) map(tofrom: m2[0:n2])
        for (j = 0; j < n2; j++) {
            m2[j] = m1[j] * m2[j];
        }
        stage[2] += omp_get_wtime() - ts;

        ts = omp_get_wtime();
        /* --- Sort (устройство): две половины в двух задачах, затем слияние --- */
        #pragma omp target teams distribute parallel for map(tofrom: m2[0:n2])
        for (k = 0; k < 2; k++) {
            if (k == 0) {
                heap_sort(m2, nl);
            } else {
                heap_sort(m2 + nl, nr);
            }
        }
        merge_sorted(m2, nl, m2 + nl, nr, m2_tmp);
        stage[3] += omp_get_wtime() - ts;

        ts = omp_get_wtime();
        /* --- Reduce (устройство): минимум ненулевого --- */
        mn = INFINITY;
        #pragma omp target teams distribute parallel for \
            map(to: m2_tmp[0:n2]) map(tofrom: mn) reduction(min:mn)
        for (j = 0; j < n2; j++) {
            double v = m2_tmp[j];

            if (v != 0.0 && v < mn) {
                mn = v;
            }
        }
        /* --- Reduce (устройство): сумма sin по чётным (целая часть M2/min) --- */
        x = 0.0;
        if (mn != INFINITY) {
            #pragma omp target teams distribute parallel for \
                map(to: m2_tmp[0:n2]) map(tofrom: x) reduction(+:x)
            for (j = 0; j < n2; j++) {
                double q = m2_tmp[j] / mn;
                double ip = trunc(q);

                if (fmod(ip, 2.0) == 0.0) {
                    x += sin(m2_tmp[j]);
                }
            }
        }
        stage[4] += omp_get_wtime() - ts;

        x_sum += x;
        if (verify) {
            printf("i=%d. X = %.9f\n", exp, x);
        }
    }
    return x_sum;
}

int main(int argc, char *argv[])
{
    int n, n2, experiments;
    int verify = 0;
    double t1, t2;
    double *m1 = NULL, *m2 = NULL, *m2_copy = NULL, *m2_tmp = NULL;
    double x_sum = 0.0;
    double stage[5] = {0.0, 0.0, 0.0, 0.0, 0.0};

    if (argc < 2) {
        fprintf(stderr, "usage: %s N [verify]\n", argv[0]);
        return 1;
    }
    n = atoi(argv[1]);
    if (n < 2) {
        fprintf(stderr, "N must be >= 2\n");
        return 1;
    }
    if (argc > 2 && argv[2][0] == 'v') {
        verify = 1;
    }
    experiments = verify ? VERIFY_EXPERIMENTS : EXPERIMENTS;
    n2 = n / 2;

    m1 = (double *)malloc((size_t)n * sizeof(double));
    m2 = (double *)malloc((size_t)n2 * sizeof(double));
    m2_copy = (double *)malloc((size_t)n2 * sizeof(double));
    m2_tmp = (double *)malloc((size_t)n2 * sizeof(double));
    if (m1 == NULL || m2 == NULL || m2_copy == NULL || m2_tmp == NULL) {
        fprintf(stderr, "out of memory\n");
        free(m1);
        free(m2);
        free(m2_copy);
        free(m2_tmp);
        return 1;
    }

    t1 = omp_get_wtime();
    x_sum = run_experiments(experiments, verify, n, n2,
                            m1, m2, m2_copy, m2_tmp, stage);
    t2 = omp_get_wtime();

    printf("\nN=%d. Milliseconds passed: %.3f\n", n, (t2 - t1) * 1000.0);
    printf("X (sum over %d experiments) = %.9f\n", experiments, x_sum);

    fprintf(stderr, "stage_ms: Generate=%.3f Map=%.3f Merge=%.3f Sort=%.3f Reduce=%.3f\n",
            stage[0] * 1000.0, stage[1] * 1000.0, stage[2] * 1000.0,
            stage[3] * 1000.0, stage[4] * 1000.0);

    free(m1);
    free(m2);
    free(m2_copy);
    free(m2_tmp);
    return 0;
}
