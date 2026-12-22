package stack.galaxy;

import stack.picture.Picture;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.math.TornadoMath;
import uk.ac.manchester.tornado.api.tile.DType;
import uk.ac.manchester.tornado.api.tile.DiagMode;
import uk.ac.manchester.tornado.api.tile.FillMode;
import uk.ac.manchester.tornado.api.tile.PartitionView;
import uk.ac.manchester.tornado.api.tile.SideMode;
import uk.ac.manchester.tornado.api.tile.Tile;
import uk.ac.manchester.tornado.api.tile.TileContext;
import uk.ac.manchester.tornado.api.tile.TransposeMode;
import uk.ac.manchester.tornado.api.types.HalfFloat;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.DoubleArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;
import uk.ac.manchester.tornado.api.types.arrays.LongArray;

/** The Java kernels of the image map: principal components, neighbour weights, exact t-SNE, attention, points of light. */
final class GalaxyKernels {

    /** Images, pixels per image, components kept. */
    static final int N = 70_000, TRAIN = 60_000, TEST = N - TRAIN, PIXELS = 784, DIM = 64;
    /** Neighbours per image (cuVS counts the image itself as the first), and points rounded up to whole tiles. */
    static final int K = 49, NP = (N + 255) / 256 * 256;
    static final int CLASSES = 16;

    static final int MOMENTUM = 0, EXAGGERATION = 1, RATE = 2, CENTER_X = 3, CENTER_Y = 4, ZOOM = 5, LIGHT = 6, CONTROLS = 8;

    private GalaxyKernels() {
    }

    // ------------------------------------------------------------------------------------ principal components

    static void centre(KernelContext ctx, ByteArray pixels, FloatArray mean, FloatArray out, HalfFloatArray half) {
        int i = ctx.globalIdx;
        if (i < N * PIXELS) {
            float v = (pixels.get(i) & 255) / 255.0f - mean.get(i % PIXELS);
            out.set(i, v);
            half.set(i, new HalfFloat(v));
        }
    }

    /** G = L Lt for the 64 x 64 matrix of inner products, by cuSolverDx. */
    static void factor(TileContext tc, FloatArray gram, FloatArray lower) {
        Tile g = tc.partition(tc.view(gram, DIM, DIM), DIM, DIM).load(0, 0);
        Tile l = tc.blas().tril(tc.solver().choleskyFactor(g, FillMode.LOWER).get(0));
        tc.partition(tc.view(lower, DIM, DIM), DIM, DIM).store(l, 0, 0);
    }

    /** Basis = Z L^-t, 16 rows per block, by cuBLASDx: its columns are orthonormal. */
    static void orthogonalise(TileContext tc, FloatArray z, FloatArray lower, FloatArray basis) {
        Tile l = tc.partition(tc.view(lower, DIM, DIM), DIM, DIM).load(0, 0);
        Tile rows = tc.partition(tc.view(z, PIXELS, DIM), 16, DIM).load(tc.bidX(), 0);
        Tile solved = tc.blas().triangularSolve(l, rows, FillMode.LOWER, DiagMode.NON_UNIT, SideMode.RIGHT, TransposeMode.TRANS);
        tc.partition(tc.view(basis, PIXELS, DIM), 16, DIM).store(solved, tc.bidX(), 0);
    }

    static void toHalf(KernelContext ctx, FloatArray in, HalfFloatArray out) {
        out.set(ctx.globalIdx, new HalfFloat(in.get(ctx.globalIdx)));
    }

    /** Copies the components to FP32 for cuVS, and scaled to unit length for the attention. */
    static void unpack(KernelContext ctx, HalfFloatArray in, FloatArray out, HalfFloatArray unit) {
        int row = ctx.globalIdx;
        if (row < N) {
            float sum = 0.0f;
            for (int d = 0; d < DIM; d++) {
                float v = in.get(row * DIM + d).getFloat32();
                out.set(row * DIM + d, v);
                sum += v * v;
            }
            float scale = 1.0f / TornadoMath.sqrt(sum + 1e-12f);
            for (int d = 0; d < DIM; d++) {
                unit.set(row * DIM + d, new HalfFloat(out.get(row * DIM + d) * scale));
            }
        }
    }

    // ------------------------------------------------------------------------------------ neighbour weights

    /**
     * Turns the neighbour distances of one image into probabilities with a fixed perplexity (a bisection for the
     * width of the Gaussian), and writes each edge in both directions. cuDF adds the two directions up.
     */
    static void weights(KernelContext ctx, LongArray ids, FloatArray distances, LongArray keys, DoubleArray values, float logPerplexity) {
        int i = ctx.globalIdx;
        if (i < N) {
            float low = 0.0f;
            float high = 1e6f;
            float beta = 1.0f;
            float nearest = distances.get(i * K + 1);
            float total = 1.0f;
            for (int step = 0; step < 40; step++) {
                total = 0.0f;
                float dot = 0.0f;
                for (int k = 1; k < K; k++) {
                    float d = distances.get(i * K + k) - nearest;
                    float p = TornadoMath.exp(-beta * d);
                    total += p;
                    dot += p * d;
                }
                float entropy = TornadoMath.log(total) + beta * dot / total;
                if (entropy > logPerplexity) {
                    low = beta;
                    beta = high > 9e5f ? beta * 2.0f : 0.5f * (low + high);
                } else {
                    high = beta;
                    beta = 0.5f * (low + high);
                }
            }
            for (int k = 0; k < K; k++) {
                long j = ids.get(i * K + k);
                float p = k == 0 || j == i ? 0.0f : TornadoMath.exp(-beta * (distances.get(i * K + k) - nearest)) / total;
                int e = 2 * (i * K + k);
                keys.set(e, (long) i * N + j);
                keys.set(e + 1, j * N + i);
                values.set(e, p / (2.0 * N));
                values.set(e + 1, p / (2.0 * N));
            }
        }
    }

    // ------------------------------------------------------------------------------------ t-SNE

    /** The pull along each edge, and the edge's share of the Kullback-Leibler divergence. */
    static void pulls(KernelContext ctx, IntArray from, IntArray to, FloatArray p, FloatArray y, FloatArray z, FloatArray pull, FloatArray loss, int edges) {
        int e = ctx.globalIdx;
        if (e < edges) {
            int a = from.get(e);
            int b = to.get(e);
            float dx = y.get(4 * a) - y.get(4 * b);
            float dy = y.get(4 * a + 1) - y.get(4 * b + 1);
            float d = 1.0f + dx * dx + dy * dy;
            float v = p.get(e);
            pull.set(e, v / d);
            loss.set(e, v > 0.0f ? v * TornadoMath.log(v * d * z.get(0)) : 0.0f);
        }
    }

    /** The push of every image on every other, one thread per image: 4.9 billion pairs. */
    static void push(KernelContext ctx, FloatArray y, FloatArray push, FloatArray mass) {
        int i = ctx.globalIdx;
        float xi = y.get(4 * i);
        float yi = y.get(4 * i + 1);
        float fx = 0.0f;
        float fy = 0.0f;
        float z = 0.0f;
        for (int j = 0; j < NP; j++) {
            float dx = xi - y.get(4 * j);
            float dy = yi - y.get(4 * j + 1);
            float q = y.get(4 * j + 2) / (1.0f + dx * dx + dy * dy);
            z += q;
            fx += q * q * dx;
            fy += q * q * dy;
        }
        push.set(2 * i, fx);
        push.set(2 * i + 1, fy);
        mass.set(i, z);
    }

    /** One step of gradient descent with momentum and a gain per coordinate, as in the t-SNE paper. */
    static void move(KernelContext ctx, FloatArray y, FloatArray pulled, FloatArray push, FloatArray z, FloatArray speed, FloatArray gain, FloatArray controls) {
        int i = ctx.globalIdx;
        if (i < N) {
            float exaggeration = controls.get(EXAGGERATION);
            float all = z.get(0) - N;
            for (int d = 0; d < 2; d++) {
                float at = y.get(4 * i + d);
                float gradient = 4.0f * (exaggeration * (at * pulled.get(4 * i + 2) - pulled.get(4 * i + d)) - push.get(2 * i + d) / all);
                float v = speed.get(2 * i + d);
                float g = gradient * v < 0.0f ? gain.get(2 * i + d) + 0.2f : gain.get(2 * i + d) * 0.8f;
                g = TornadoMath.max(g, 0.01f);
                v = controls.get(MOMENTUM) * v - controls.get(RATE) * g * gradient;
                gain.set(2 * i + d, g);
                speed.set(2 * i + d, v);
                y.set(4 * i + d, at + v);
            }
        }
    }

    // ------------------------------------------------------------------------------------ attention

    /**
     * Classifies 16 test images per block by attention over all training images: scores q . k, softmax, and a
     * weighted vote of the labels. The vectors have unit length, so no score exceeds 1 and exp cannot overflow.
     */
    static void vote(TileContext tc, HalfFloatArray unit, HalfFloatArray labels, FloatArray votes, float sharpness) {
        PartitionView qv = tc.partition(tc.viewStrided(unit, TRAIN * DIM, TEST, DIM, DIM), 16, DIM);
        PartitionView kv = tc.partition(tc.view(unit, TRAIN, DIM), 32, DIM);
        PartitionView lv = tc.partition(tc.view(labels, TRAIN, CLASSES), 32, CLASSES);
        Tile q = qv.load(tc.bidX(), 0);
        Tile sum = tc.zeros(DType.F32, 16, CLASSES);
        for (int j = 0; j < TRAIN / 32; j++) {
            Tile scores = tc.mma(q, tc.transpose(kv.load(j, 0)), tc.zeros(DType.F32, 16, 32));
            Tile w = tc.exp(tc.mul(tc.sub(scores, 1.0), sharpness));
            sum = tc.add(sum, tc.matmul(w, tc.cast(lv.load(j, 0), DType.F32)));
        }
        Tile total = tc.broadcast(tc.reshape(tc.sum(sum, 1), 16, 1), 16, CLASSES);
        tc.partition(tc.view(votes, TEST, CLASSES), 16, CLASSES).store(tc.div(sum, total), tc.bidX(), 0);
    }

    // ------------------------------------------------------------------------------------ points of light

    static void darken(KernelContext ctx, IntArray light) {
        light.set(ctx.globalIdx, 0);
    }

    /** Adds one image to the picture as a small soft dot in the colour of its class. */
    static void shine(KernelContext ctx, FloatArray y, IntArray label, FloatArray palette, FloatArray controls, IntArray light) {
        int i = ctx.globalIdx;
        if (i < N) {
            float px = (y.get(4 * i) - controls.get(CENTER_X)) * controls.get(ZOOM) + Picture.W * 0.5f;
            float py = (y.get(4 * i + 1) - controls.get(CENTER_Y)) * controls.get(ZOOM) + Picture.H * Galaxy.MIDDLE;
            int cx = (int) px;
            int cy = (int) py;
            int c = label.get(i);
            float strength = controls.get(LIGHT) * 65536.0f;
            for (int dy = -2; dy <= 2; dy++) {
                for (int dx = -2; dx <= 2; dx++) {
                    int x = cx + dx;
                    int yy = cy + dy;
                    if (x >= 0 && x < Picture.W && yy >= 0 && yy < Picture.H) {
                        float ex = x + 0.5f - px;
                        float ey = yy + 0.5f - py;
                        float s = strength * TornadoMath.exp(-(ex * ex + ey * ey) * 0.8f);
                        int at = yy * Picture.W + x;
                        ctx.atomicAdd(light, at, (int) (s * palette.get(3 * c)));
                        ctx.atomicAdd(light, Picture.W * Picture.H + at, (int) (s * palette.get(3 * c + 1)));
                        ctx.atomicAdd(light, 2 * Picture.W * Picture.H + at, (int) (s * palette.get(3 * c + 2)));
                    }
                }
            }
        }
    }

    static void expose(KernelContext ctx, IntArray light, FloatArray out) {
        out.set(ctx.globalIdx, light.get(ctx.globalIdx) / 65536.0f);
    }
}
