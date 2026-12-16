#include <mpi.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

typedef struct {
    MPI_Comm comm;
    int n, workers, rank, first, rows, count, period;
    const char *dir;
    double *a;
} Matrix;

static void die(const char *msg) {
    fprintf(stderr, "%s\n", msg);
    MPI_Abort(MPI_COMM_WORLD, 2);
    exit(2);
}

static void check(int rc) {
    if (rc != MPI_SUCCESS) {
        char msg[MPI_MAX_ERROR_STRING];
        int len;
        MPI_Error_string(rc, msg, &len);
        die(msg);
    }
}

static int number(const char *s) {
    char *end;
    long v = strtol(s, &end, 10);
    if (*end || v < 1 || v > 46340) die("Expected integer in 1..46340");
    return (int)v;
}

static int owner(const Matrix *m, int i) {
    int q = m->n / m->workers, e = m->n % m->workers;
    return i < e * (q + 1) ? i / (q + 1) : e + (i - e * (q + 1)) / q;
}

/* Index-based generator: a replacement can regenerate any original row. */
static double entry(int n, int i, int j) {
    if (i == j) return 1.0 + 2.0 * n;

    uint32_t z = (uint32_t)i * (n + 1) + j + 75u;
    z ^= z >> 16;
    z *= 0x7feb352du;
    z ^= z >> 15;
    z *= 0x846ca68bu;
    z ^= z >> 16;
    return (z % 100) / (j == n ? 10.0 : 100.0);
}

static void initialize(Matrix *m) {
    for (int k = 0; k < m->rows; ++k)
        for (int j = 0; j <= m->n; ++j)
            m->a[k * (m->n + 1) + j] = entry(m->n, m->first + k, j);
}

static void eliminate(Matrix *m, int i, double *row) {
    int n = m->n, root = owner(m, i);

    if (root == m->rank)
        memcpy(row, m->a + (i - m->first) * (n + 1), (n + 1) * sizeof(double));
    MPI_Bcast(row, n + 1, MPI_DOUBLE, root, m->comm);

    for (int k = 0; k < m->rows; ++k) {
        if (m->first + k <= i) continue;

        double *a = m->a + k * (n + 1);
        double factor = a[i] / row[i];
        for (int j = i + 1; j <= n; ++j) a[j] -= factor * row[j];
        a[i] = 0;
    }
}

static void solve(Matrix *m, double *x) {
    int n = m->n;

    for (int j = n - 1; j >= 0; --j) {
        int root = owner(m, j);
        if (root == m->rank) {
            double *a = m->a + (j - m->first) * (n + 1);
            double sum = 0;
            for (int k = j + 1; k < n; ++k) sum += a[k] * x[k];
            x[j] = (a[n] - sum) / a[j];
        }

        MPI_Bcast(x + j, 1, MPI_DOUBLE, root, m->comm);
    }
}

static uint64_t checksum(const Matrix *m) {
    uint64_t h = UINT64_C(14695981039346656037) ^ m->first, result;
    const unsigned char *p = (const unsigned char *)m->a;

    for (size_t i = 0; i < m->count * sizeof(double); ++i)
        h = (h ^ p[i]) * UINT64_C(1099511628211);

    MPI_Allreduce(&h, &result, 1, MPI_UINT64_T, MPI_BXOR, m->comm);
    return result;
}

enum { FIELDS = 7 };
#define MAGIC UINT64_C(0x47415553534d5049)
_Static_assert(sizeof(double) == 8, "Requires 8-byte doubles");

static int complete(MPI_Status *status, MPI_Datatype type, int expected) {
    int actual;
    check(MPI_Get_count(status, type, &actual));
    return actual == expected;
}

static int checkpoint(Matrix *m, int step, int save) {
    char path[1024], tmp[1030];
    snprintf(path, sizeof path, "%s/step-%05d.bin", m->dir, step);
    snprintf(tmp, sizeof tmp, "%s.tmp", path);

    uint64_t header[FIELDS] = {MAGIC, 1, m->n, m->workers, m->period, step, 0};
    MPI_Offset stride = (m->n + 1) * sizeof(double);
    MPI_Offset offset = sizeof header + m->first * stride;
    MPI_Offset size = sizeof header + m->n * stride;
    MPI_File f;
    MPI_Status status;
    int ok = 1;

    if (save) {
        header[6] = checksum(m);
        check(MPI_File_open(m->comm, tmp, MPI_MODE_WRONLY | MPI_MODE_CREATE,
                            MPI_INFO_NULL, &f));
        check(MPI_File_set_size(f, size));

        check(MPI_File_write_at_all(f, offset, m->a, m->count, MPI_DOUBLE, &status));
        if (!complete(&status, MPI_DOUBLE, m->count)) die("Short matrix write");
        check(MPI_File_sync(f));

        if (!m->rank) {
            check(MPI_File_write_at(f, 0, header, FIELDS, MPI_UINT64_T, &status));
            if (!complete(&status, MPI_UINT64_T, FIELDS)) die("Short header write");
        }
        check(MPI_File_sync(f));
        check(MPI_File_close(&f));

        MPI_Barrier(m->comm);
        if (!m->rank) {
            if (rename(tmp, path)) die("Cannot publish checkpoint");
            printf("saved=%d\n", step);
        }
        MPI_Barrier(m->comm);
        return 1;
    }

    if (!m->rank) {
        struct stat st;
        ok = stat(path, &st) == 0 && st.st_size == size;
    }
    MPI_Bcast(&ok, 1, MPI_INT, 0, m->comm);
    if (!ok) return 0;

    check(MPI_File_open(m->comm, path, MPI_MODE_RDONLY, MPI_INFO_NULL, &f));
    uint64_t actual[FIELDS] = {0};
    check(MPI_File_read_at_all(f, 0, actual, FIELDS, MPI_UINT64_T, &status));
    ok = complete(&status, MPI_UINT64_T, FIELDS) &&
         !memcmp(header, actual, sizeof header - sizeof(uint64_t));

    check(MPI_File_read_at_all(f, offset, m->a, m->count, MPI_DOUBLE, &status));
    uint64_t hash = checksum(m);
    ok = ok && complete(&status, MPI_DOUBLE, m->count) && hash == actual[6];
    check(MPI_File_close(&f));

    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, m->comm);
    return ok;
}

static int restore(Matrix *m, int limit) {
    for (int k = limit - limit % m->period; k > 0; k -= m->period) {
        if (checkpoint(m, k, 0)) return k;
        if (!m->rank) printf("rejected=%d\n", k);
    }

    initialize(m);
    return 0;
}

static int verify(Matrix *m, const double *x) {
    double error = 0;

    for (int k = 0; k < m->rows; ++k) {
        int i = m->first + k;
        double sum = 0;
        for (int j = 0; j < m->n; ++j) sum += entry(m->n, i, j) * x[j];
        double diff = fabs(sum - entry(m->n, i, m->n));
        error = isfinite(diff) ? fmax(error, diff) : INFINITY;
    }

    MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_MAX, m->comm);

    if (!m->rank) {
        printf("residual=%.17g\nX", error);
        for (int i = 0; i < m->n; ++i) printf(" %a", x[i]);
        puts("");
    }

    return error < 1e-9;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int id, total;
    MPI_Comm_rank(MPI_COMM_WORLD, &id);
    MPI_Comm_size(MPI_COMM_WORLD, &total);

    if (argc < 5)
        die("Usage: gauss N workers period directory [fail_step ... | --resume]");

    Matrix m = {.n = number(argv[1]), .workers = number(argv[2]),
                .period = number(argv[3]), .dir = argv[4]};
    int resume = argc == 6 && !strcmp(argv[5], "--resume");
    int failures = resume ? 0 : argc - 5;

    if (strlen(m.dir) > 990 || m.workers > m.n || m.workers + failures > total)
        die("Check path, worker count and number of spares");

    int prev = 0;
    for (int j = 0; j < failures; ++j) {
        int step = number(argv[5 + j]);
        if (step <= prev || step >= m.n) die("Require 0 < fail1 < ... < N");
        prev = step;
    }

    if (!id) {
        struct stat st;
        if (resume) {
            if (stat(m.dir, &st) || !S_ISDIR(st.st_mode)) die("Missing directory");
        } else if (mkdir(m.dir, 0700)) die("Provide a new writable directory");
    }

    int slot = id < m.workers ? id : -1;
    int limit = resume ? m.n : 0, ok = 1;

    for (int epoch = 0; epoch <= failures; ++epoch) {
        int stop = epoch == failures ? m.n : number(argv[5 + epoch]);

        /* All ranks know the fault schedule. Idle ranks wait in the next split
           or the final reduction. They never enter a worker collective. */
        MPI_Comm_split(MPI_COMM_WORLD, slot < 0 ? MPI_UNDEFINED : 0, slot, &m.comm);

        if (slot >= 0) {
            MPI_Comm_rank(m.comm, &m.rank);
            int q = m.n / m.workers, e = m.n % m.workers;
            m.first = slot * q + (slot < e ? slot : e);
            m.rows = q + (slot < e);
            m.count = m.rows * (m.n + 1);

            m.a = malloc(sizeof(double) * m.count);
            double *buf = malloc(sizeof(double) * (m.n + 1));
            if (!m.a || !buf) die("Allocation failed");

            int start = restore(&m, limit);
            if (!slot) printf("epoch=%d root=%d start=%d stop=%d\n", epoch, id, start, stop);

            for (int i = start; i < stop; ++i) {
                eliminate(&m, i, buf);
                if ((i + 1) % m.period == 0) checkpoint(&m, i + 1, 1);
            }
            MPI_Barrier(m.comm);

            if (stop == m.n) {
                solve(&m, buf);
                ok = verify(&m, buf);
            }

            free(buf);
            free(m.a);
            MPI_Comm_free(&m.comm);
        }

        if (stop < m.n) {
            int victim = owner(&m, stop - 1);
            if (slot == victim) {
                printf("failure=%d slot=%d out=%d in=%d\n",
                       stop, slot, id, m.workers + epoch);
                slot = -1;
            }

            if (id == m.workers + epoch) slot = victim;
            limit = stop;
        }
    }

    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    MPI_Finalize();
    return !ok;
}
