/* Matrix products for one element type. Included once for float and once for
 * double, with T, V (a 16-byte vector of T) and NAME(x) defined. */

enum { NAME(LANES) = sizeof(V) / sizeof(T), NAME(WIDE) = 2 * NAME(LANES) };

static inline V NAME(load)(const T *p) { V v; memcpy(&v, p, sizeof v); return v; }
static inline void NAME(store)(T *p, V v) { memcpy(p, &v, sizeof v); }

#define AT(base, stride, i) (*(const T *)((base) + (stride) * (i)))

/* out[rows][WIDE] = sum over p of a[row][p] * b[p][WIDE] */
static inline __attribute__((always_inline)) void
NAME(block)(int rows, npy_intp k, const T *const *a, const T *b, T *out)
{
    V c[4][2] = {{{0}}};
    for (npy_intp p = 0; p < k; p++, b += NAME(WIDE)) {
        V left = NAME(load)(b), right = NAME(load)(b + NAME(LANES));
        for (int r = 0; r < rows; r++) {
            V x = (V){0} + a[r][p];
            c[r][0] += x * left;
            c[r][1] += x * right;
        }
    }
    for (int r = 0; r < rows; r++) {
        NAME(store)(out + r * NAME(WIDE), c[r][0]);
        NAME(store)(out + r * NAME(WIDE) + NAME(LANES), c[r][1]);
    }
}

/* y = x B: a row times a matrix. */
static void
NAME(row_times_matrix)(npy_intp k, npy_intp n, const char *x, npy_intp xs, const char *b,
                       npy_intp b_row, npy_intp b_col, char *y, npy_intp ys)
{
    if (b_col == sizeof(T) && ys == sizeof(T)) {
        T *restrict out = (T *)y;
        memset(out, 0, n * sizeof(T));
        npy_intp p = 0;
        for (; p + 4 <= k; p += 4) {
            const T *b0 = (const T *)(b + b_row * p), *b1 = (const T *)(b + b_row * (p + 1));
            const T *b2 = (const T *)(b + b_row * (p + 2)), *b3 = (const T *)(b + b_row * (p + 3));
            T x0 = AT(x, xs, p), x1 = AT(x, xs, p + 1), x2 = AT(x, xs, p + 2), x3 = AT(x, xs, p + 3);
            for (npy_intp j = 0; j < n; j++) out[j] += x0 * b0[j] + x1 * b1[j] + x2 * b2[j] + x3 * b3[j];
        }
        for (; p < k; p++) {
            const T *row = (const T *)(b + b_row * p);
            T value = AT(x, xs, p);
            for (npy_intp j = 0; j < n; j++) out[j] += value * row[j];
        }
        return;
    }
    for (npy_intp j = 0; j < n; j++) {
        const char *column = b + b_col * j;
        T total = 0;
        npy_intp p = 0;
        if (b_row == sizeof(T) && xs == sizeof(T)) {
            V sum = {0};
            for (; p + NAME(LANES) <= k; p += NAME(LANES)) {
                sum += NAME(load)((const T *)x + p) * NAME(load)((const T *)column + p);
            }
            for (int i = 0; i < NAME(LANES); i++) total += sum[i];
        }
        for (; p < k; p++) total += AT(x, xs, p) * AT(column, b_row, p);
        *(T *)(y + ys * j) = total;
    }
}

/* c (m x n) = a (m x k) b (k x n), every array with any strides. */
static int
NAME(product)(npy_intp m, npy_intp k, npy_intp n, const char *a, npy_intp a_row, npy_intp a_col,
              const char *b, npy_intp b_row, npy_intp b_col, char *c, npy_intp c_row, npy_intp c_col)
{
    if (m == 1 || k == 0) {
        for (npy_intp i = 0; i < m; i++) {
            NAME(row_times_matrix)(k, n, a, a_col, b, b_row, b_col, c + c_row * i, c_col);
        }
        return 0;
    }
    if (n == 1) {
        NAME(row_times_matrix)(k, m, b, b_row, a, a_col, a_row, c, c_row);
        return 0;
    }
    const int wide = NAME(WIDE);
    npy_intp depth = k < DEPTH ? k : DEPTH, panels = (n + wide - 1) / wide;
    T *packed = scratch((panels * wide + 4) * depth * sizeof(T));
    if (!packed) return -1;
    T *rows_packed = packed + panels * wide * depth;

    for (npy_intp p0 = 0; p0 < k; p0 += DEPTH) {
        npy_intp kc = k - p0 < DEPTH ? k - p0 : DEPTH;
        /* b as panels of WIDE columns, so the inner loop reads straight on */
        for (npy_intp j = 0; j < n; j += wide) {
            T *to = packed + j * kc;
            int cols = n - j < wide ? (int)(n - j) : wide;
            const char *from = b + b_row * p0 + b_col * j;
            if (cols == wide && b_col == sizeof(T)) {
                for (npy_intp p = 0; p < kc; p++, to += wide, from += b_row) memcpy(to, from, wide * sizeof(T));
            } else {
                for (npy_intp p = 0; p < kc; p++, to += wide, from += b_row) {
                    for (int q = 0; q < cols; q++) to[q] = AT(from, b_col, q);
                    for (int q = cols; q < wide; q++) to[q] = 0;
                }
            }
        }
        for (npy_intp i = 0; i < m; i += 4) {
            int rows = m - i < 4 ? (int)(m - i) : 4;
            const T *left[4];
            for (int r = 0; r < rows; r++) {
                const char *from = a + a_row * (i + r) + a_col * p0;
                if (a_col == sizeof(T)) {
                    left[r] = (const T *)from;
                } else {
                    T *to = rows_packed + r * kc;
                    for (npy_intp p = 0; p < kc; p++) to[p] = AT(from, a_col, p);
                    left[r] = to;
                }
            }
            for (npy_intp j = 0; j < n; j += wide) {
                T out[4 * NAME(WIDE)];
                const T *panel = packed + j * kc;
                switch (rows) {
                    case 4: NAME(block)(4, kc, left, panel, out); break;
                    case 3: NAME(block)(3, kc, left, panel, out); break;
                    case 2: NAME(block)(2, kc, left, panel, out); break;
                    default: NAME(block)(1, kc, left, panel, out);
                }
                int cols = n - j < wide ? (int)(n - j) : wide;
                for (int r = 0; r < rows; r++) {
                    char *to = c + c_row * (i + r) + c_col * j;
                    const T *from = out + r * wide;
                    if (cols == wide && c_col == sizeof(T)) {
                        if (p0) for (int q = 0; q < wide; q++) ((T *)to)[q] += from[q];
                        else memcpy(to, from, wide * sizeof(T));
                    } else {
                        for (int q = 0; q < cols; q++) {
                            T *at = (T *)(to + c_col * q);
                            *at = p0 ? *at + from[q] : from[q];
                        }
                    }
                }
            }
        }
    }
    return 0;
}

/* The inner loop of np.matmul, whose core shapes are (m,k),(k,n)->(m,n). */
static void
NAME(matmul)(char **args, const npy_intp *dims, const npy_intp *steps, void *unused)
{
    char *a = args[0], *b = args[1], *c = args[2];
    for (npy_intp i = 0; i < dims[0]; i++, a += steps[0], b += steps[1], c += steps[2]) {
        if (NAME(product)(dims[1], dims[2], dims[3], a, steps[3], steps[4], b, steps[5], steps[6],
                          c, steps[7], steps[8]) < 0) {
            out_of_memory();
            return;
        }
    }
}

#undef AT
