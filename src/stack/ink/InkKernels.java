package stack.ink;

import stack.picture.Picture;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.math.TornadoMath;
import uk.ac.manchester.tornado.api.tile.DType;
import uk.ac.manchester.tornado.api.tile.FillMode;
import uk.ac.manchester.tornado.api.tile.PartitionView;
import uk.ac.manchester.tornado.api.tile.TensorView;
import uk.ac.manchester.tornado.api.tile.Tile;
import uk.ac.manchester.tornado.api.tile.TileContext;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;

/**
 * The Java kernels of the ink simulation. Velocity is one complex number per cell, u + iv, so that a single
 * complex FFT carries both components. The box is periodic. KernelContext kernels name their threads, TileContext
 * kernels describe what one block of the picture does.
 */
final class InkKernels {

    static final int W = Picture.W, H = Picture.H;
    /** The stirring force lives on a coarse grid and is interpolated. */
    static final int SW = 16, SH = 8;
    /** The motion estimate uses a picture four times smaller, in patches of 8 x 8. */
    static final int MW = W / 4, MH = H / 4, P = 8, PATCHES = MW / P * (MH / P);

    /** Slots of the control array that changes every frame. */
    static final int MOUSE_X = 0, MOUSE_Y = 1, MOUSE_DX = 2, MOUSE_DY = 3, SOURCE = 4, FADE = 5, STIR = 6, CONTROLS = 8;

    private InkKernels() {
    }

    // ------------------------------------------------------------------------------------ stirring

    /** Keeps the stirring force smooth in time: mostly the old force, a little fresh noise from cuRAND. */
    static void smoothNoise(KernelContext ctx, FloatArray noise, FloatArray stir) {
        int i = ctx.globalIdx;
        stir.set(i, 0.97f * stir.get(i) + 0.24f * noise.get(i));
    }

    private static float weight(float t, int k) {
        // Cubic B-spline: smooth enough for its derivatives to be used as a force.
        float a = 1.0f - t;
        if (k == 0) {
            return a * a * a / 6.0f;
        } else if (k == 1) {
            return (3.0f * t * t * t - 6.0f * t * t + 4.0f) / 6.0f;
        } else if (k == 2) {
            return (3.0f * a * a * a - 6.0f * a * a + 4.0f) / 6.0f;
        }
        return t * t * t / 6.0f;
    }

    private static int wrap(int i, int n) {
        return i & (n - 1);
    }

    // ------------------------------------------------------------------------------------ velocity

    /** Carries the velocity along itself, then adds the stirring force and the mouse. */
    static void moveVelocity(KernelContext ctx, FloatArray v, FloatArray stir, FloatArray controls, FloatArray out) {
        int x = ctx.globalIdx;
        int y = ctx.globalIdy;
        int i = y * W + x;
        float px = x - v.get(2 * i);
        float py = y - v.get(2 * i + 1);
        float fx = TornadoMath.floor(px);
        float fy = TornadoMath.floor(py);
        float tx = px - fx;
        float ty = py - fy;
        int x0 = wrap((int) fx, W);
        int x1 = wrap((int) fx + 1, W);
        int y0 = wrap((int) fy, H) * W;
        int y1 = wrap((int) fy + 1, H) * W;
        float w00 = (1.0f - tx) * (1.0f - ty);
        float w10 = tx * (1.0f - ty);
        float w01 = (1.0f - tx) * ty;
        float w11 = tx * ty;
        float u = w00 * v.get(2 * (y0 + x0)) + w10 * v.get(2 * (y0 + x1)) + w01 * v.get(2 * (y1 + x0)) + w11 * v.get(2 * (y1 + x1));
        float w = w00 * v.get(2 * (y0 + x0) + 1) + w10 * v.get(2 * (y0 + x1) + 1) + w01 * v.get(2 * (y1 + x0) + 1) + w11 * v.get(2 * (y1 + x1) + 1);

        float sx = x * ((float) SW / W);
        float sy = y * ((float) SH / H);
        int cx = (int) sx;
        int cy = (int) sy;
        float forceX = 0.0f;
        float forceY = 0.0f;
        for (int b = 0; b < 4; b++) {
            float wy = weight(sy - cy, b);
            int row = wrap(cy + b - 1, SH) * SW;
            for (int a = 0; a < 4; a++) {
                float s = wy * weight(sx - cx, a);
                int c = row + wrap(cx + a - 1, SW);
                forceX += s * stir.get(2 * c);
                forceY += s * stir.get(2 * c + 1);
            }
        }
        float strength = controls.get(STIR);
        float mx = x - controls.get(MOUSE_X);
        float my = y - controls.get(MOUSE_Y);
        float near = TornadoMath.exp(-(mx * mx + my * my) / (60.0f * 60.0f));
        out.set(2 * i, u + strength * forceX + near * controls.get(MOUSE_DX));
        out.set(2 * i + 1, w + strength * forceY + near * controls.get(MOUSE_DY));
    }

    /**
     * Makes the velocity divergence-free, in the spectrum: each wave loses the part that points along its own
     * direction. The spectrum of u + iv holds both components; the wave at -k separates them again.
     */
    static void project(TileContext tc, FloatArray spectrum, FloatArray out) {
        Tile rows = tc.reshape(tc.add(tc.iota(DType.S32, 8), tc.bidY() * 8), 8, 1);
        Tile cols = tc.reshape(tc.add(tc.iota(DType.S32, 64), tc.bidX() * 64), 1, 64);
        Tile noRow = tc.zeros(DType.S32, 8, 1);
        Tile noCol = tc.zeros(DType.S32, 1, 64);
        Tile mirrorRows = tc.select(tc.equalTo(rows, 0), noRow, tc.add(tc.mul(rows, -1.0), H));
        Tile mirrorCols = tc.select(tc.equalTo(cols, 0), noCol, tc.add(tc.mul(cols, -1.0), W));
        TensorView z = tc.view(spectrum, H, 2 * W);
        Tile re = tc.gather(z, rows, tc.mul(cols, 2.0));
        Tile im = tc.gather(z, rows, tc.add(tc.mul(cols, 2.0), 1.0));
        Tile reMirror = tc.gather(z, mirrorRows, tc.mul(mirrorCols, 2.0));
        Tile imMirror = tc.gather(z, mirrorRows, tc.add(tc.mul(mirrorCols, 2.0), 1.0));

        // The spectra of u and of v.
        Tile ur = tc.mul(tc.add(re, reMirror), 0.5);
        Tile ui = tc.mul(tc.sub(im, imMirror), 0.5);
        Tile vr = tc.mul(tc.add(im, imMirror), 0.5);
        Tile vi = tc.mul(tc.sub(reMirror, re), 0.5);

        Tile kx = tc.mul(tc.cast(tc.select(tc.lessThan(cols, W / 2), cols, tc.sub(cols, W)), DType.F32), 2 * Math.PI / W);
        Tile ky = tc.mul(tc.cast(tc.select(tc.lessThan(rows, H / 2), rows, tc.sub(rows, H)), DType.F32), 2 * Math.PI / H);
        kx = tc.broadcast(kx, 8, 64);
        ky = tc.broadcast(ky, 8, 64);
        Tile k2 = tc.add(tc.mul(kx, kx), tc.mul(ky, ky));
        Tile safe = tc.maximum(k2, 1e-12);
        Tile dr = tc.div(tc.add(tc.mul(kx, ur), tc.mul(ky, vr)), safe);
        Tile di = tc.div(tc.add(tc.mul(kx, ui), tc.mul(ky, vi)), safe);
        ur = tc.sub(ur, tc.mul(kx, dr));
        ui = tc.sub(ui, tc.mul(kx, di));
        vr = tc.sub(vr, tc.mul(ky, dr));
        vi = tc.sub(vi, tc.mul(ky, di));

        // Viscosity, a slow drag on the largest swirls, and the 1 / N of the inverse FFT.
        Tile keep = tc.mul(tc.exp(tc.mul(k2, -0.02)), 0.998 / ((double) W * H));
        TensorView o = tc.view(out, H, 2 * W);
        tc.scatter(o, rows, tc.mul(cols, 2.0), tc.mul(tc.sub(ur, vi), keep));
        tc.scatter(o, rows, tc.add(tc.mul(cols, 2.0), 1.0), tc.mul(tc.add(ui, vr), keep));
    }

    // ------------------------------------------------------------------------------------ ink

    private static float cubic(float a, float b, float c, float d, float t) {
        float m = 0.5f * (c - a);
        float n = 0.5f * (d - b);
        float t2 = t * t;
        float t3 = t2 * t;
        return (2.0f * t3 - 3.0f * t2 + 1.0f) * b + (t3 - 2.0f * t2 + t) * m + (3.0f * t2 - 2.0f * t3) * c + (t3 - t2) * n;
    }

    private static float row(FloatArray ink, int at, int x0, int x1, int x2, int x3, float t) {
        return cubic(ink.get(at + x0), ink.get(at + x1), ink.get(at + x2), ink.get(at + x3), t);
    }

    /** Half a time step for the three colours: follow the flow backwards, read there with a cubic filter. */
    static void moveInk(KernelContext ctx, FloatArray ink, FloatArray v, FloatArray words, FloatArray controls, FloatArray out) {
        int x = ctx.globalIdx;
        int y = ctx.globalIdy;
        int i = y * W + x;
        // Midpoint rule: the velocity half way back is a better guide than the one here.
        int hx = wrap((int) TornadoMath.floor(x - 0.25f * v.get(2 * i) + 0.5f), W);
        int hy = wrap((int) TornadoMath.floor(y - 0.25f * v.get(2 * i + 1) + 0.5f), H);
        int h = hy * W + hx;
        float px = x - 0.5f * v.get(2 * h);
        float py = y - 0.5f * v.get(2 * h + 1);
        float fx = TornadoMath.floor(px);
        float fy = TornadoMath.floor(py);
        float tx = px - fx;
        float ty = py - fy;
        int ix = (int) fx;
        int iy = (int) fy;
        int x0 = wrap(ix - 1, W);
        int x1 = wrap(ix, W);
        int x2 = wrap(ix + 1, W);
        int x3 = wrap(ix + 2, W);
        int y0 = wrap(iy - 1, H) * W;
        int y1 = wrap(iy, H) * W;
        int y2 = wrap(iy + 1, H) * W;
        int y3 = wrap(iy + 2, H) * W;
        float source = controls.get(SOURCE);
        float fade = controls.get(FADE);
        for (int c = 0; c < 3; c++) {
            int o = c * W * H;
            float value = cubic(row(ink, o + y0, x0, x1, x2, x3, tx), row(ink, o + y1, x0, x1, x2, x3, tx), //
                    row(ink, o + y2, x0, x1, x2, x3, tx), row(ink, o + y3, x0, x1, x2, x3, tx), ty);
            // The cubic may overshoot: stay between the four nearest values.
            float a = ink.get(o + y1 + x1);
            float b = ink.get(o + y1 + x2);
            float e = ink.get(o + y2 + x1);
            float f = ink.get(o + y2 + x2);
            value = TornadoMath.max(TornadoMath.min(TornadoMath.min(a, b), TornadoMath.min(e, f)), value);
            value = TornadoMath.min(TornadoMath.max(TornadoMath.max(a, b), TornadoMath.max(e, f)), value);
            out.set(o + i, value * fade + source * words.get(o + i));
        }
    }

    // ------------------------------------------------------------------------------------ motion from pictures

    /** Brightness of the picture, four times smaller. */
    static void brightness(KernelContext ctx, FloatArray ink, FloatArray out) {
        int x = ctx.globalIdx;
        int y = ctx.globalIdy;
        float sum = 0.0f;
        for (int c = 0; c < 3; c++) {
            for (int j = 0; j < 4; j++) {
                for (int i = 0; i < 4; i++) {
                    sum += ink.get((c * H + y * 4 + j) * W + x * 4 + i);
                }
            }
        }
        out.set(y * MW + x, sum / 16.0f);
    }

    /**
     * Each pixel gives one equation: gradient . motion = -change. A holds the gradients of an 8 x 8 patch
     * (64 x 2), b the changes (64 x 1).
     */
    static void equations(KernelContext ctx, FloatArray before, FloatArray after, FloatArray a, FloatArray b) {
        int x = ctx.globalIdx;
        int y = ctx.globalIdy;
        int left = y * MW + wrap(x - 1, MW);
        int right = y * MW + wrap(x + 1, MW);
        int up = wrap(y - 1, MH) * MW + x;
        int down = wrap(y + 1, MH) * MW + x;
        int here = y * MW + x;
        float ix = 0.25f * (before.get(right) - before.get(left) + after.get(right) - after.get(left));
        float iy = 0.25f * (before.get(down) - before.get(up) + after.get(down) - after.get(up));
        int patch = y / P * (MW / P) + x / P;
        int k = patch * 64 + y % P * P + x % P;
        a.set(2 * k, ix);
        a.set(2 * k + 1, iy);
        b.set(k, before.get(here) - after.get(here));
    }

    /** The motion of one patch: a least-squares problem, solved with NVIDIA's cuSolverDx inside this kernel. */
    static void motion(TileContext tc, FloatArray a, FloatArray b, FloatArray flow) {
        int p = tc.bidX();
        Tile at = tc.transpose(tc.reshape(tc.partition(tc.view(a, PATCHES, 64, 2), 1, 64, 2).load(p, 0, 0), 64, 2));
        Tile rhs = tc.reshape(tc.partition(tc.view(b, PATCHES, 64, 1), 1, 64, 1).load(p, 0, 0), 64, 1);
        Tile rows = tc.broadcast(tc.iota(DType.S32, 2, 1), 2, 2);
        Tile cols = tc.broadcast(tc.iota(DType.S32, 1, 2), 2, 2);
        Tile ridge = tc.select(tc.equalTo(rows, cols), tc.full(DType.F32, 1e-4, 2, 2), tc.zeros(DType.F32, 2, 2));
        Tile normal = tc.add(tc.matmul(at, tc.transpose(at)), ridge);
        Tile v = tc.solver().choleskySolve(normal, tc.matmul(at, rhs), FillMode.LOWER).get(0);
        // Beside the motion: determinant and trace of the 2 x 2 matrix. They say whether the patch has enough texture.
        Tile xx = tc.extract(normal, 1, 1, 0, 0);
        Tile yy = tc.extract(normal, 1, 1, 1, 1);
        Tile xy = tc.extract(normal, 1, 1, 0, 1);
        Tile trust = tc.concat(tc.sub(tc.mul(xx, yy), tc.mul(xy, xy)), tc.add(xx, yy), 1);
        tc.partition(tc.view(flow, PATCHES, 4), 1, 4).store(tc.concat(tc.reshape(v, 1, 2), trust, 1), p, 0);
    }

    // ------------------------------------------------------------------------------------ audit

    /** For the audit: each wave's divergence, and beside it the size it is compared with. */
    static void divergence(KernelContext ctx, FloatArray spectrum, FloatArray divergence, FloatArray gradient) {
        int x = ctx.globalIdx;
        int y = ctx.globalIdy;
        int i = 2 * (y * W + x);
        int m = 2 * (wrap(-y, H) * W + wrap(-x, W));
        float ur = 0.5f * (spectrum.get(i) + spectrum.get(m));
        float ui = 0.5f * (spectrum.get(i + 1) - spectrum.get(m + 1));
        float vr = 0.5f * (spectrum.get(i + 1) + spectrum.get(m + 1));
        float vi = 0.5f * (spectrum.get(m) - spectrum.get(i));
        float kx = (x < W / 2 ? x : x - W) * (2.0f * TornadoMath.floatPI() / W);
        float ky = (y < H / 2 ? y : y - H) * (2.0f * TornadoMath.floatPI() / H);
        float k = TornadoMath.sqrt(kx * kx + ky * ky);
        divergence.set(i, (kx * ur + ky * vr) / (W * H));
        divergence.set(i + 1, (kx * ui + ky * vi) / (W * H));
        gradient.set(i, k * TornadoMath.sqrt(ur * ur + ui * ui) / (W * H));
        gradient.set(i + 1, k * TornadoMath.sqrt(vr * vr + vi * vi) / (W * H));
    }
}
