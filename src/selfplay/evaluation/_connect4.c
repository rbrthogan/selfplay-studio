/* Exact integer-valued depth-five Connect 4 bot. All stochastic choices stay
 * in Python. Columns have six playable bits and a sentinel to avoid wraparound. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <math.h>

typedef struct {
    int cells[42], heights[7], count;
    double scores[81], terminal;
} Position;

static int four(uint64_t stones) {
    const int steps[] = {1, 6, 7, 8};
    for (int i = 0; i < 4; ++i) {
        uint64_t pairs = stones & (stones >> steps[i]);
        if (pairs & (pairs >> (2 * steps[i]))) return 1;
    }
    return 0;
}

/* Index in itertools.product((-1, 0, 1), repeat=4) from the acting side. */
static double window(const Position *p, int side, int start, int stride) {
    const int *s = &p->cells[start];
    int code = 27 * s[0] + 9 * s[stride] + 3 * s[2 * stride] + s[3 * stride];
    return p->scores[40 + side * code];
}

static double heuristic(const Position *p, int side) {
    double score = 0.0;
    for (int r = 0; r < 6; ++r) {
        score += 6 * side * p->cells[r * 7 + 3];
        for (int c = 0; c < 7; ++c) {
            int i = r * 7 + c;
            if (c < 4) score += window(p, side, i, 1);
            if (r < 3) {
                score += window(p, side, i, 7);
                if (c < 4) score += window(p, side, i, 8);
                if (c >= 3) score += window(p, side, i, 6);
            }
        }
    }
    return score;
}

static double score_move(Position *p, int side, uint64_t own, uint64_t other,
                         int col, int depth, double alpha, double beta) {
    int height = p->heights[col];
    own |= UINT64_C(1) << (7 * col + height);
    if (four(own)) return p->terminal + depth;
    if (p->count == 41) return 0.0;
    int square = 7 * (5 - height) + col;
    p->cells[square] = side;
    ++p->heights[col];
    ++p->count;
    double best = -INFINITY;
    if (depth == 0) {
        best = heuristic(p, -side);
    } else {
        const int order[] = {3, 2, 4, 1, 5, 0, 6};
        for (int i = 0; i < 7; ++i) {
            int action = order[i];
            if (p->heights[action] == 6) continue;
            double score = score_move(p, -side, other, own, action, depth - 1, -beta, -alpha);
            if (score > best) best = score;
            if (score > alpha) alpha = score;
            if (alpha >= beta) break;
        }
    }
    --p->count;
    --p->heights[col];
    p->cells[square] = 0;
    return -best;
}

static PyObject *depth5(PyObject *module, PyObject *args) {
    Position p = {0};
    PyObject *board, *scores;
    int player;
    if (!PyArg_ParseTuple(args, "O!iO!d", &PyTuple_Type, &board, &player,
                          &PyTuple_Type, &scores, &p.terminal)) return NULL;
    if (PyTuple_Size(board) != 42 || PyTuple_Size(scores) != 81 || (player != 0 && player != 1)) {
        PyErr_SetString(PyExc_ValueError, "Invalid Connect 4 position or heuristic.");
        return NULL;
    }
    for (int i = 0; i < 81; ++i) {
        p.scores[i] = PyFloat_AsDouble(PyTuple_GetItem(scores, i));
        if (PyErr_Occurred()) return NULL;
    }
    uint64_t bits[2] = {0};
    for (int col = 0; col < 7; ++col) {
        for (int row = 0; row < 6; ++row) {
            int square = 7 * (5 - row) + col;
            long cell = PyLong_AsLong(PyTuple_GetItem(board, square));
            if (PyErr_Occurred()) return NULL;
            if (!cell) continue;
            if ((cell != 1 && cell != -1) || p.heights[col] != row) {
                PyErr_SetString(PyExc_ValueError, "Invalid Connect 4 column.");
                return NULL;
            }
            p.cells[square] = (int)cell;
            bits[cell < 0] |= UINT64_C(1) << (7 * col + row);
            ++p.heights[col];
            ++p.count;
        }
    }
    PyObject *result = PyTuple_New(7);
    if (!result) return NULL;
    for (int col = 0; col < 7; ++col) {
        double score = p.heights[col] == 6 ? 0.0 :
            score_move(&p, player ? -1 : 1, bits[player], bits[1-player],
                       col, 4, -INFINITY, INFINITY);
        PyObject *item = PyFloat_FromDouble(score);
        if (!item) {
            Py_DECREF(result);
            return NULL;
        }
        PyTuple_SetItem(result, col, item);
    }
    return result;
}

/* Compact, lossless keys for nonterminal canonical network inputs. Each
 * column has six cells and a sentinel. Occupancy determines the progress
 * and legal planes. The third board preserves the exact last-move plane. */
typedef struct { uint64_t own, other, last; } Key;

static PyObject *input_key(PyObject *module, PyObject *arg) {
    if (!PyBytes_Check(arg) || PyBytes_Size(arg) != 5 * 42 * sizeof(float)) {
        PyErr_SetString(PyExc_ValueError, "Expected a float32 Connect 4 observation.");
        return NULL;
    }
    float planes[3][42];
    memcpy(planes, PyBytes_AsString(arg), sizeof planes);
    Key key = {0};
    for (int c = 0; c < 7; ++c) {
        for (int h = 0; h < 6; ++h) {
            uint64_t bit = UINT64_C(1) << (7 * c + h);
            int i = c + 7 * (5 - h);
            if (planes[0][i]) key.own |= bit;
            if (planes[1][i]) key.other |= bit;
            if (planes[2][i]) key.last |= bit;
        }
    }
    return PyBytes_FromStringAndSize((const char *)&key, sizeof key);
}

static int read_key(PyObject *arg, Key *key) {
    if (!PyBytes_Check(arg) || PyBytes_Size(arg) != sizeof(Key)) {
        PyErr_SetString(PyExc_ValueError, "Invalid Connect 4 key.");
        return 0;
    }
    memcpy(key, PyBytes_AsString(arg), sizeof(Key));
    return 1;
}

static PyObject *input_step(PyObject *module, PyObject *args) {
    PyObject *raw;
    int col;
    if (!PyArg_ParseTuple(args, "Oi", &raw, &col)) return NULL;
    Key key;
    if (!read_key(raw, &key)) return NULL;
    if (col < 0 || col >= 7) {
        PyErr_SetString(PyExc_ValueError, "Invalid Connect 4 column.");
        return NULL;
    }
    uint64_t occupied = key.own | key.other;
    uint64_t bottom = UINT64_C(1) << (7 * col);
    uint64_t move = (occupied + bottom) & ~occupied & (bottom * 63);
    if (!move) {
        PyErr_SetString(PyExc_ValueError, "Full Connect 4 column.");
        return NULL;
    }
    Key child = {key.other, key.own | move, move};
    if (four(child.other)) return PyLong_FromLong(-1);
    occupied |= move;
    int mask = 0;
    for (int c = 0; c < 7; ++c)
        if (!(occupied & (UINT64_C(32) << (7 * c)))) mask |= 1 << c;
    if (!mask) return PyLong_FromLong(0);
    return Py_BuildValue("(y#i)", (const char *)&child, (Py_ssize_t)sizeof child, mask);
}

/* Only cache misses require a new 840-byte observation. */
typedef float Observation[5][42];

static void write_planes(Key key, char *dest) {
    float planes[5][42] = {0};
    uint64_t occupied = key.own | key.other;
    int count = 0;
    for (int c = 0; c < 7; ++c) {
        if (!(occupied & (UINT64_C(32) << (7 * c)))) planes[3][c] = 1.0f;
        for (int h = 0; h < 6; ++h) {
            uint64_t bit = UINT64_C(1) << (7 * c + h);
            int i = c + 7 * (5 - h);
            planes[0][i] = !!(key.own & bit);
            planes[1][i] = !!(key.other & bit);
            planes[2][i] = !!(key.last & bit);
            count += !!(occupied & bit);
        }
    }
    float progress = (float)(count / 42.0);
    for (int i = 0; i < 42; ++i) planes[4][i] = progress;
    memcpy(dest, planes, sizeof planes);
}

static PyObject *input_planes(PyObject *module, PyObject *raw) {
    Key key;
    if (!read_key(raw, &key)) return NULL;
    Observation planes;
    write_planes(key, (char *)planes);
    return PyBytes_FromStringAndSize((const char *)planes, sizeof planes);
}

/* Expand the ordered, deduplicated keys into one writable NCHW array.
 * No PyTorch/NumPy pointers or borrowed storage outlive the call. */
static PyObject *input_batch(PyObject *module, PyObject *keys) {
    if (!PyTuple_Check(keys)) {
        PyErr_SetString(PyExc_TypeError, "Expected a tuple of Connect 4 keys.");
        return NULL;
    }
    Py_ssize_t n = PyTuple_Size(keys);
    if (n > PY_SSIZE_T_MAX / (Py_ssize_t)sizeof(Observation)) return PyErr_NoMemory();
    PyObject *result = PyByteArray_FromStringAndSize(NULL, n * sizeof(Observation));
    if (!result) return NULL;
    char *dest = PyByteArray_AsString(result);
    for (Py_ssize_t i = 0; i < n; ++i) {
        Key key;
        if (!read_key(PyTuple_GetItem(keys, i), &key)) {
            Py_DECREF(result);
            return NULL;
        }
        write_planes(key, dest + i * sizeof(Observation));
    }
    return result;
}

static PyMethodDef methods[] = {
    {"input_batch", input_batch, METH_O, NULL},
    {"input_key", input_key, METH_O, NULL},
    {"input_planes", input_planes, METH_O, NULL},
    {"input_step", input_step, METH_VARARGS, NULL},
    {"depth5", depth5, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_connect4", NULL, -1, methods};
PyMODINIT_FUNC PyInit__connect4(void) { return PyModule_Create(&module); }
