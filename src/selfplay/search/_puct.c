/* Numeric PUCT tree for batched searches. Python owns every game state, model
 * output, legal action ID and RNG. No Python references escape a call. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#define NAME "selfplay.search._puct.Tree"
#define UNSEEN (-1)
#define TERMINAL (-2)

typedef struct {
    double prior, value_sum, reward;
    Py_ssize_t parent, first, width, slot, visits;
    int flip;
} Entry;

typedef struct {
    Entry *entries;
    Py_ssize_t count, capacity, cursor, slots;
    double c_puct;
} Tree;

static void release(PyObject *capsule) {
    Tree *tree = PyCapsule_GetPointer(capsule, NAME);
    if (!tree) return;
    PyMem_Free(tree->entries);
    PyMem_Free(tree);
}

static PyObject *create(PyObject *module, PyObject *arg) {
    double c_puct = PyFloat_AsDouble(arg);
    if (PyErr_Occurred()) return NULL;
    Tree *tree = PyMem_Calloc(1, sizeof(Tree));
    if (!tree) return PyErr_NoMemory();
    tree->c_puct = c_puct;
    tree->entries = PyMem_Calloc(32, sizeof(Entry));
    if (!tree->entries) {
        PyMem_Free(tree);
        return PyErr_NoMemory();
    }
    tree->count = tree->slots = 1;
    tree->capacity = 32;
    PyObject *capsule = PyCapsule_New(tree, NAME, release);
    if (!capsule) {
        PyMem_Free(tree->entries);
        PyMem_Free(tree);
    }
    return capsule;
}

/* The same pairwise float64 sum used by branch_softmax. */
static double pairwise_sum(const double *v, Py_ssize_t n) {
    double partial[8] = {0};
    Py_ssize_t whole = n - n % 8;
    for (Py_ssize_t i = 0; i < whole; ++i)
        partial[i % 8] += v[i];
    double left = (partial[0] + partial[1]) + (partial[2] + partial[3]);
    double right = (partial[4] + partial[5]) + (partial[6] + partial[7]);
    double total = left + right;
    for (Py_ssize_t i = whole; i < n; ++i)
        total += v[i];
    return total;
}

/* Attach the priors exactly once, in Python legal-action order. */
static PyObject *expand_impl(PyObject *args, int logits) {
    PyObject *capsule, *weights = NULL, *legal = NULL;
    const char *row = NULL;
    Py_ssize_t length = 0;
    int compensated = 0;
    if (logits == 2) {
        /* Native FP32 row in action-ID order. Copy out of possibly unaligned bytes. */
        if (!PyArg_ParseTuple(args, "Oy#O!p", &capsule, &row, &length,
                              &PyTuple_Type, &legal, &compensated)) return NULL;
        if (length % sizeof(float) || length > 128 * (Py_ssize_t)sizeof(float) ||
            PyTuple_Size(legal) > length / (Py_ssize_t)sizeof(float)) {
            PyErr_SetString(PyExc_ValueError, "Expected up to 128 float32 logits.");
            return NULL;
        }
    } else if (logits) {
        if (!PyArg_ParseTuple(args, "OO!p", &capsule, &PyList_Type, &weights, &compensated)) return NULL;
    } else if (!PyArg_ParseTuple(args, "OO!", &capsule, &PyList_Type, &weights)) return NULL;
    Tree *tree = PyCapsule_GetPointer(capsule, NAME);
    if (!tree) return NULL;
    Py_ssize_t n = legal ? PyTuple_Size(legal) : PyList_Size(weights);
    Entry *node = tree->entries + tree->cursor;
    if (n <= 0 || node->slot < 0 || node->width) {
        PyErr_SetString(PyExc_ValueError, "Expected an unexpanded node with legal actions.");
        return NULL;
    }
    if (n > PY_SSIZE_T_MAX / (2 * (Py_ssize_t)sizeof(Entry)) - tree->count)
        return PyErr_NoMemory();
    Py_ssize_t size = tree->count + n;
    if (size > tree->capacity) {
        Entry *entries = PyMem_Realloc(tree->entries, (size + size / 8) * sizeof(Entry));
        if (!entries) return PyErr_NoMemory();
        tree->entries = entries;
        tree->capacity = size + size / 8;
        node = entries + tree->cursor;
    }
    memset(tree->entries + tree->count, 0, n * sizeof(Entry));
    double gathered[128];
    double peak = -INFINITY;
    int valid = 1;
    for (Py_ssize_t i = 0; i < n; ++i) {
        Entry *edge = tree->entries + tree->count + i;
        if (legal) {
            PyObject *item = PyTuple_GetItem(legal, i);
            if (!PyLong_CheckExact(item)) {
                PyErr_SetString(PyExc_TypeError, "Expected integer action IDs.");
                return NULL;
            }
            Py_ssize_t index = PyLong_AsSsize_t(item);
            if (index < 0 || index >= length / (Py_ssize_t)sizeof(float)) {
                if (!PyErr_Occurred())
                    PyErr_SetString(PyExc_ValueError, "Action ID is out of range.");
                return NULL;
            }
            float value;
            memcpy(&value, row + index * sizeof(float), sizeof(float));
            edge->prior = value;
        } else {
            PyObject *weight = PyList_GetItem(weights, i);
            if (!PyFloat_CheckExact(weight)) {
                PyErr_SetString(PyExc_TypeError, "Expected a list of float priors.");
                return NULL;
            }
            edge->prior = PyFloat_AsDouble(weight);
        }
        if (logits) {
            if (edge->prior > peak) peak = edge->prior;
            if (!isfinite(edge->prior)) valid = 0;
        }
        edge->parent = tree->cursor;
        edge->slot = UNSEEN;
    }
    if (logits) {
        const int wide = legal && n > 16;
        Entry *first = tree->entries + tree->count;
        /* Match sum(weights) in MCTS._softmax_legal_logits. Python 3.12+
         * uses a compensated sum. These terms are all finite and positive. */
        double total = 0, error = 0;
        for (Py_ssize_t i = 0; i < n; ++i) {
            double w = first[i].prior = valid ? exp(first[i].prior - peak) : 1.0;
            if (wide) {
                gathered[i] = w;
                continue;
            }
            double next = total + w;
            if (compensated) error += total >= w ? (total - next) + w : (w - next) + total;
            total = next;
        }
        total = wide ? pairwise_sum(gathered, n) : total + error;
        for (Py_ssize_t i = 0; i < n; ++i)
            first[i].prior /= total;
    }
    node->first = tree->count;
    node->width = n;
    tree->count = size;
    Py_RETURN_NONE;
}

static PyObject *expand(PyObject *module, PyObject *args) {
    return expand_impl(args, 0);
}

static PyObject *expand_logits(PyObject *module, PyObject *args) {
    return expand_impl(args, 1);
}

static PyObject *expand_gather(PyObject *module, PyObject *args) {
    return expand_impl(args, 2);
}

static void backup(Tree *tree, double value) {
    while (tree->cursor) {
        Entry *edge = tree->entries + tree->cursor;
        if (edge->flip) value = -value;
        ++edge->visits;
        edge->value_sum += value;
        tree->cursor = edge->parent;
    }
    ++tree->entries[0].visits;
}

static PyObject *choose(PyObject *module, PyObject *capsule) {
    Tree *tree = PyCapsule_GetPointer(capsule, NAME);
    if (!tree) return NULL;
    for (;;) {
        Entry *node = tree->entries + tree->cursor;
        if (node->slot == TERMINAL) {
            backup(tree, node->reward);
            Py_RETURN_NONE;
        }
        if (!node->width) {
            if (node->slot == UNSEEN) {
                Entry *parent = tree->entries + node->parent;
                return Py_BuildValue("(nn)", parent->slot, tree->cursor - parent->first);
            }
            return PyLong_FromSsize_t(node->slot);
        }
        /* Non-root edges include one visit from their first evaluation. */
        Py_ssize_t visits = node->visits - (tree->cursor != 0);
        double scale = sqrt(visits > 1 ? (double)visits : 1.0);
        double best = -INFINITY;
        Py_ssize_t chosen = -1;
        for (Py_ssize_t i = node->first; i < node->first + node->width; ++i) {
            Entry *child = tree->entries + i;
            double count = (double)child->visits;
            double value = count ? child->value_sum / count : 0.0;
            double bonus = tree->c_puct * child->prior * scale / (1.0 + count);
            if (value + bonus > best) {
                best = value + bonus;
                chosen = i;
            }
        }
        if (chosen < 0) {
            PyErr_SetString(PyExc_ValueError, "No selectable action.");
            return NULL;
        }
        tree->cursor = chosen;
    }
}

static PyObject *update(PyObject *module, PyObject *args) {
    PyObject *capsule;
    double value;
    int switched, terminal;
    if (!PyArg_ParseTuple(args, "Odpp", &capsule, &value, &switched, &terminal)) return NULL;
    Tree *tree = PyCapsule_GetPointer(capsule, NAME);
    if (!tree) return NULL;
    Entry *node = tree->entries + tree->cursor;
    if (node->slot != UNSEEN) {
        PyErr_SetString(PyExc_ValueError, "Expected a fresh leaf.");
        return NULL;
    }
    node->slot = terminal ? TERMINAL : tree->slots++;
    node->flip = switched;
    node->reward = value;
    backup(tree, value);
    Py_RETURN_NONE;
}

static PyObject *stats(PyObject *module, PyObject *capsule) {
    Tree *tree = PyCapsule_GetPointer(capsule, NAME);
    if (!tree) return NULL;
    Entry *root = tree->entries;
    PyObject *result = PyList_New(root->width);
    if (!result) return NULL;
    for (Py_ssize_t i = 0; i < root->width; ++i) {
        Entry *e = tree->entries + root->first + i;
        PyObject *row = Py_BuildValue("(nd)", e->visits, e->value_sum);
        if (!row) {
            Py_DECREF(result);
            return NULL;
        }
        PyList_SetItem(result, i, row);
    }
    return result;
}

/* Canonical planes for the validated board codes in the JS game contract.
 * Bytearray keeps the result writable and independent on every call. */
static PyObject *grid_planes(PyObject *module, PyObject *args) {
    PyObject *board, *extra;
    int player;
    double progress;
    if (!PyArg_ParseTuple(args, "O!idO!", &PyTuple_Type, &board, &player,
                          &progress, &PyTuple_Type, &extra)) return NULL;
    Py_ssize_t cells = PyTuple_Size(board);
    Py_ssize_t features = PyTuple_Size(extra);
    if (cells <= 0 || cells > 361 || features > 20 || (player != 0 && player != 1)
        || !(progress >= 0.0 && progress <= 1.0)) {
        PyErr_SetString(PyExc_ValueError, "Invalid board or turn.");
        return NULL;
    }
    PyObject *output = PyByteArray_FromStringAndSize(NULL, (6 + features) * cells * sizeof(float));
    if (!output) return NULL;
    float *out = (float *)PyByteArray_AsString(output);
    memset(out, 0, 4 * cells * sizeof(float));
    int own = 1 - 2 * player;
    for (Py_ssize_t i = 0; i < cells; ++i) {
        PyObject *item = PyTuple_GetItem(board, i);
        if (!PyLong_CheckExact(item)) goto bad;
        long code = PyLong_AsLong(item);
        if (PyErr_Occurred() || code < -1 || code > 3) goto bad;
        if (code) {
            int channel = (code == own) ? 0 : (code == -own) ? 1 : (int)code;
            out[channel * cells + i] = 1.0f;
        }
        out[4 * cells + i] = (float)own;
        out[5 * cells + i] = (float)progress;
    }
    for (Py_ssize_t p = 0; p < features; ++p) {
        PyObject *plane = PyTuple_GetItem(extra, p);
        if (!PyTuple_Check(plane) || PyTuple_Size(plane) != cells) goto bad;
        for (Py_ssize_t i = 0; i < cells; ++i) {
            PyObject *item = PyTuple_GetItem(plane, i);
            if (!PyFloat_CheckExact(item) && !PyLong_CheckExact(item)) goto bad;
            double value = PyFloat_AsDouble(item);
            if (PyErr_Occurred() || !(value >= -1.0 && value <= 1.0)) goto bad;
            out[(6 + p) * cells + i] = (float)value;
        }
    }
    return output;
bad:
    Py_DECREF(output);
    PyErr_SetString(PyExc_ValueError, "Invalid board cell or feature plane.");
    return NULL;
}

/* Mirror NumPy's short contiguous float64 reduction order for wide branches.
 * NumPy can use a vectorized exp with different rounding. The Python side
 * probes for equivalent results before enabling this optional operation. */
static PyObject *branch_softmax(PyObject *module, PyObject *values) {
    if (!PyList_CheckExact(values)) {
        PyErr_SetString(PyExc_TypeError, "Expected a list of logits.");
        return NULL;
    }
    Py_ssize_t n = PyList_Size(values);
    if (n <= 16 || n > 128) {
        PyErr_SetString(PyExc_ValueError, "Expected 17 to 128 logits.");
        return NULL;
    }
    double v[128], peak = -INFINITY;
    int valid = 1;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject *item = PyList_GetItem(values, i);
        if (!PyFloat_CheckExact(item)) {
            PyErr_SetString(PyExc_TypeError, "Expected float logits.");
            return NULL;
        }
        v[i] = PyFloat_AsDouble(item);
        if (v[i] > peak) peak = v[i];
        if (!isfinite(v[i])) valid = 0;
    }
    for (Py_ssize_t i = 0; i < n; ++i)
        v[i] = valid ? exp(v[i] - peak) : 1.0;
    double total = pairwise_sum(v, n);
    PyObject *out = PyList_New(n);
    if (!out) return NULL;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject *value = PyFloat_FromDouble(v[i] / total);
        if (!value || PyList_SetItem(out, i, value)) {
            Py_DECREF(out);
            return NULL;
        }
    }
    return out;
}

/* Pydantic has already checked tuple lengths, scalar fields and feature
 * planes. Validate both integer vectors in one pass, without a Python set. */
static PyObject *grid_ids(PyObject *module, PyObject *args) {
    PyObject *board, *legal;
    int actions;
    if (!PyArg_ParseTuple(args, "O!O!i", &PyTuple_Type, &board, &PyTuple_Type, &legal,
                          &actions)) return NULL;
    if (actions < 2 || actions > 4096 || PyTuple_Size(legal) > actions) Py_RETURN_FALSE;
    unsigned char seen[4096 / 8];
    memset(seen, 0, (actions + 7) / 8);
    Py_ssize_t n = PyTuple_Size(board);
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject *item = PyTuple_GetItem(board, i);
        if (!PyLong_CheckExact(item)) Py_RETURN_FALSE;
        long value = PyLong_AsLong(item);
        if (value == -1 && PyErr_Occurred()) {
            PyErr_Clear();
            Py_RETURN_FALSE;
        }
        if (value < -1 || value > 3) Py_RETURN_FALSE;
    }
    n = PyTuple_Size(legal);
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject *item = PyTuple_GetItem(legal, i);
        if (!PyLong_CheckExact(item)) Py_RETURN_FALSE;
        long value = PyLong_AsLong(item);
        if (value < 0 || value >= actions) {
            if (PyErr_Occurred()) PyErr_Clear();
            Py_RETURN_FALSE;
        }
        unsigned char bit = (unsigned char)(1u << (value % 8));
        if (seen[value / 8] & bit) Py_RETURN_FALSE;
        seen[value / 8] |= bit;
    }
    Py_RETURN_TRUE;
}

/* A canonical Othello input consists of four bit planes and two constants.
 * Pass history and the ply counter both matter even for identical discs.
 * Keep these 40-byte keys until a cache miss needs a full 1536-byte row. */
typedef float OthelloPlanes[6][64];
typedef struct {
    uint64_t own, other, legal, last;
    float passes, progress;
} OthelloKey;

static PyObject *othello_key(PyObject *module, PyObject *raw) {
    if (!PyBytes_Check(raw) || PyBytes_Size(raw) != sizeof(OthelloPlanes)) {
        PyErr_SetString(PyExc_ValueError, "Expected six Othello float32 planes.");
        return NULL;
    }
    OthelloPlanes planes;
    memcpy(planes, PyBytes_AsString(raw), sizeof planes);
    OthelloKey key = {0};
    for (int i = 0; i < 64; ++i) {
        uint64_t bit = UINT64_C(1) << i;
        if (planes[0][i]) key.own |= bit;
        if (planes[1][i]) key.other |= bit;
        if (planes[2][i]) key.legal |= bit;
        if (planes[3][i]) key.last |= bit;
    }
    key.passes = planes[4][0];
    key.progress = planes[5][0];
    return PyBytes_FromStringAndSize((const char *)&key, sizeof key);
}

static int read_othello(PyObject *arg, OthelloKey *key) {
    if (!PyBytes_Check(arg) || PyBytes_Size(arg) != sizeof *key) {
        PyErr_SetString(PyExc_ValueError, "Invalid Othello key.");
        return 0;
    }
    memcpy(key, PyBytes_AsString(arg), sizeof *key);
    return 1;
}

static PyObject *othello_batch(PyObject *module, PyObject *keys) {
    if (!PyTuple_Check(keys)) {
        PyErr_SetString(PyExc_TypeError, "Expected a tuple of Othello keys.");
        return NULL;
    }
    Py_ssize_t n = PyTuple_Size(keys);
    if (n > PY_SSIZE_T_MAX / (Py_ssize_t)sizeof(OthelloPlanes)) return PyErr_NoMemory();
    PyObject *batch = PyByteArray_FromStringAndSize(NULL, n * sizeof(OthelloPlanes));
    if (!batch) return NULL;
    char *dest = PyByteArray_AsString(batch);
    for (Py_ssize_t row = 0; row < n; ++row) {
        OthelloKey key;
        if (!read_othello(PyTuple_GetItem(keys, row), &key)) {
            Py_DECREF(batch);
            return NULL;
        }
        OthelloPlanes planes;
        for (int i = 0; i < 64; ++i) {
            uint64_t bit = UINT64_C(1) << i;
            planes[0][i] = !!(key.own & bit);
            planes[1][i] = !!(key.other & bit);
            planes[2][i] = !!(key.legal & bit);
            planes[3][i] = !!(key.last & bit);
            planes[4][i] = key.passes;
            planes[5][i] = key.progress;
        }
        memcpy(dest, planes, sizeof planes);
        dest += sizeof planes;
    }
    return batch;
}

/* Find all opponent runs bracketed at the near end by 'from'. Edge files
 * cannot be interior to a horizontal/diagonal run. Vertical runs can use
 * every file. Unsigned overflow discards bits beyond the top/bottom row. */
#define RUNS(dir) do { \
    uint64_t run = (from dir step) & capturable; \
    run |= (run dir step) & capturable; \
    uint64_t pairs = capturable & (capturable dir step); \
    run |= (run dir (2 * step)) & pairs; \
    run |= (run dir (2 * step)) & pairs; \
    uint64_t ends = run dir step; \
    result |= anchors ? ((ends & anchors) ? run : 0) : ends; \
} while (0)

static uint64_t othello_runs(uint64_t from, uint64_t other, uint64_t anchors) {
    /* With one placement and a friendly anchor, return just the discs to
     * flip. With all friendly discs and no anchors, return possible ends. */
    static const int steps[] = {1, 7, 8, 9};
    uint64_t result = 0;
    for (int i = 0; i < 4; ++i) {
        int step = steps[i];
        uint64_t capturable = step == 8 ? other : other & UINT64_C(0x7e7e7e7e7e7e7e7e);
        RUNS(<<);
        RUNS(>>);
    }
    return result;
}
#undef RUNS

static PyObject *othello_step(PyObject *module, PyObject *args) {
    PyObject *raw;
    int action;
    if (!PyArg_ParseTuple(args, "Oi", &raw, &action)) return NULL;
    OthelloKey key;
    if (!read_othello(raw, &key)) return NULL;
    if (action < 0 || action > 64 ||
        (action == 64 ? key.legal != 0 : !(key.legal & (UINT64_C(1) << action)))) {
        PyErr_SetString(PyExc_ValueError, "Invalid Othello action.");
        return NULL;
    }
    uint64_t own = key.own, other = key.other, placed = 0;
    if (action < 64) {
        placed = UINT64_C(1) << action;
        uint64_t flips = othello_runs(placed, other, own);
        if (!own || !flips || ((own | other) & placed)) {
            PyErr_SetString(PyExc_ValueError, "Illegal Othello placement.");
            return NULL;
        }
        own |= placed | flips;
        other &= ~flips;
    } else if (othello_runs(own, other, 0) & ~(own | other)) {
        PyErr_SetString(PyExc_ValueError, "Illegal Othello pass.");
        return NULL;
    }
    /* The next player owns 'other', including after a forced pass. */
    if ((own | other) == UINT64_MAX || (!placed && key.passes > 0)) {
        int margin = 0;
        for (int i = 0; i < 64; ++i) {
            uint64_t bit = UINT64_C(1) << i;
            margin += !!(other & bit) - !!(own & bit);
        }
        return PyLong_FromLong((margin > 0) - (margin < 0));
    }
    uint64_t legal = othello_runs(other, own, 0) & ~(own | other);
    /* Recover the integer ply before dividing again. Repeated floating
     * additions would change the bytes compared with encode_state(). */
    double ply = round(key.progress * 66.0) + 1.0;
    OthelloKey child = {other, own, legal, placed, placed ? 0.0f : 0.5f,
                        ply >= 66.0 ? 1.0f : (float)(ply / 66.0)};
    int count = 0;
    for (uint64_t bits = legal; bits; bits &= bits - 1) ++count;
    PyObject *moves = PyTuple_New(count ? count : 1);
    if (!moves) return NULL;
    int index = 0;
    for (int i = 0; i <= 64; ++i) {
        if (i == 64 ? !count : !!(legal & (UINT64_C(1) << i))) {
            PyObject *item = PyLong_FromLong(i);
            if (!item) { Py_DECREF(moves); return NULL; }
            PyTuple_SetItem(moves, index++, item);
        }
    }
    return Py_BuildValue("(y#N)", (const char *)&child, (Py_ssize_t)sizeof child, moves);
}

/* Four-way connected regions of a rectangular integer board. Each member
 * enters the queue once, and each neighbouring empty is listed once per
 * group. Contacts count shared edges, including corners of the same eye. */
#define MAX_CELLS (19 * 19)
static PyObject *index_tuple(const int *indices, int count) {
    PyObject *result = PyTuple_New(count);
    if (!result) return NULL;
    for (int i = 0; i < count; ++i) {
        PyObject *item = PyLong_FromLong(indices[i]);
        if (!item || PyTuple_SetItem(result, i, item)) {
            Py_DECREF(result);
            return NULL;
        }
    }
    return result;
}

static PyObject *grid_groups(PyObject *module, PyObject *args) {
    PyObject *board;
    int rows, cols;
    if (!PyArg_ParseTuple(args, "O!ii", &PyTuple_Type, &board, &rows, &cols)) return NULL;
    if (rows < 1 || rows > 19 || cols < 1 || cols > 19 ||
        PyTuple_Size(board) != rows * cols) {
        PyErr_SetString(PyExc_ValueError, "Expected one cell per square on a 1 to 19 by 1 to 19 board.");
        return NULL;
    }
    int cells = rows * cols;
    long colors[MAX_CELLS];
    for (int i = 0; i < cells; ++i) {
        colors[i] = PyLong_AsLong(PyTuple_GetItem(board, i));
        if (colors[i] == -1 && PyErr_Occurred()) return NULL;
    }
    int queue[MAX_CELLS], freeCells[MAX_CELLS], open[MAX_CELLS], nOpen = 0;
    int visited[MAX_CELLS] = {0}, seen[MAX_CELLS] = {0};
    PyObject *regions = PyList_New(0);
    if (!regions) return NULL;
    for (int start = 0; start < cells; ++start) {
        if (visited[start]) continue;
        long color = colors[start];
        int tail = 1, nFree = 0, contacts = 0;
        queue[0] = start;
        visited[start] = 1;
        for (int head = 0; head < tail; ++head) {
            int p = queue[head], col = p % cols;
            int adjacent[4] = {p - cols, p + cols, col ? p - 1 : -1,
                               col + 1 < cols ? p + 1 : -1};
            for (int k = 0; k < 4; ++k) {
                int q = adjacent[k];
                if (q < 0 || q >= cells) continue;
                if (!colors[q]) {
                    if (!color) {
                        open[nOpen++] = p;
                        break;
                    }
                    ++contacts;
                    if (seen[q] != start + 1) {
                        seen[q] = start + 1;
                        freeCells[nFree++] = q;
                    }
                } else if (colors[q] == color && !visited[q]) {
                    visited[q] = 1;
                    queue[tail++] = q;
                }
            }
        }
        if (!color) continue;
        PyObject *members = index_tuple(queue, tail);
        if (!members) goto fail;
        PyObject *liberties = index_tuple(freeCells, nFree);
        if (!liberties) { Py_DECREF(members); goto fail; }
        PyObject *group = Py_BuildValue("(NNi)", members, liberties, contacts);
        if (!group) goto fail;
        int failed = PyList_Append(regions, group);
        Py_DECREF(group);
        if (failed) goto fail;
    }
    PyObject *empty = index_tuple(open, nOpen);
    if (!empty) goto fail;
    return Py_BuildValue("(NN)", empty, regions);
fail:
    Py_DECREF(regions);
    return NULL;
}
#undef MAX_CELLS

static PyMethodDef methods[] = {
    {"grid_groups", grid_groups, METH_VARARGS, NULL},
    {"othello_key", othello_key, METH_O, NULL},
    {"othello_batch", othello_batch, METH_O, NULL},
    {"othello_step", othello_step, METH_VARARGS, NULL},
    {"grid_ids", grid_ids, METH_VARARGS, NULL},
    {"grid_planes", grid_planes, METH_VARARGS, NULL},
    {"create", create, METH_O, NULL},
    {"expand", expand, METH_VARARGS, NULL},
    {"expand_logits", expand_logits, METH_VARARGS, NULL},
    {"expand_gather", expand_gather, METH_VARARGS, NULL},
    {"choose", choose, METH_O, NULL},
    {"update", update, METH_VARARGS, NULL},
    {"stats", stats, METH_O, NULL},
    {"branch_softmax", branch_softmax, METH_O, NULL},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_puct", NULL, -1, methods};
PyMODINIT_FUNC PyInit__puct(void) { return PyModule_Create(&module); }
