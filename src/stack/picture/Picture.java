package stack.picture;

import static uk.ac.manchester.tornado.api.enums.DataTransferMode.FIRST_EXECUTION;

import stack.Gpu;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.tile.DType;
import uk.ac.manchester.tornado.api.tile.PartitionView;
import uk.ac.manchester.tornado.api.tile.TensorView;
import uk.ac.manchester.tornado.api.tile.Tile;
import uk.ac.manchester.tornado.api.tile.TileContext;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;
import uk.ac.manchester.tornado.cudnn.CuDnn;

/**
 * The last three tasks of both scenes: light in, screen pixels out. A Java kernel shrinks the picture, cuDNN blurs
 * it into a glow, and a CUDA Tile kernel adds the glow and grades the colours.
 */
public final class Picture {

    public static final int W = 2048, H = 1024;
    /** The glow is computed on a picture eight times smaller. */
    private static final int GW = W / 8, GH = H / 8, GLOW = 33;

    private final FloatArray small = new FloatArray(3 * GW * GH), glow = new FloatArray(3 * GW * GH);
    private final FloatArray filter = glowFilter();

    /** Appends the tasks. {@code light} holds three planes, red, green and blue. */
    public void addTo(TaskGraph g, FloatArray light, IntArray picture) {
        g.transferToDevice(FIRST_EXECUTION, filter, COLOURS) //
                .task("shrink", Picture::shrink, new KernelContext(), light, small) //
                .libraryTask("glow", CuDnn::cudnnConv2d, small, filter, glow, 1, 3, GH, GW, 3, GLOW, GLOW, GLOW / 2, 1) //
                .task("grade", Picture::grade, new TileContext(), light, glow, COLOURS, picture);
    }

    public void addTo(GridScheduler grid, String graph) {
        grid.addWorkerGrid(graph + ".shrink", Gpu.threads(GW, GH, 32, 8));
        grid.addWorkerGrid(graph + ".grade", Gpu.blocks(W / 64, H / 8));
    }

    /** Averages 8 x 8 cells: the input of the glow. */
    static void shrink(KernelContext ctx, FloatArray ink, FloatArray small) {
        int x = ctx.globalIdx;
        int y = ctx.globalIdy;
        for (int c = 0; c < 3; c++) {
            float sum = 0.0f;
            for (int j = 0; j < 8; j++) {
                for (int i = 0; i < 8; i++) {
                    sum += ink.get((c * H + y * 8 + j) * W + x * 8 + i);
                }
            }
            small.set((c * GH + y) * GW + x, sum / 64.0f);
        }
    }

    /**
     * One 8 x 64 block of the final picture: ink plus glow, a 4 x 4 colour matrix as a tile matmul, a film-like
     * tone curve, and the pixels packed for the screen.
     */
    static void grade(TileContext tc, FloatArray ink, FloatArray glow, FloatArray colours, IntArray picture) {
        int bx = tc.bidX();
        int by = tc.bidY();
        PartitionView iv = tc.partition(tc.view(ink, 3, H, W), 1, 8, 64);
        Tile alpha = tc.zeros(DType.F32, 1, 512);
        Tile rgb = tc.concat(tc.concat(tc.reshape(iv.load(0, by, bx), 1, 512), tc.reshape(iv.load(1, by, bx), 1, 512), 0), //
                tc.concat(tc.reshape(iv.load(2, by, bx), 1, 512), alpha, 0), 0);

        // The glow is eight times smaller: blend its four nearest pixels.
        Tile gy = tc.mul(tc.add(tc.cast(tc.iota(DType.S32, 8), DType.F32), 0.5), 0.125);
        Tile gx = tc.mul(tc.add(tc.cast(tc.iota(DType.S32, 64), DType.F32), 0.5), 0.125);
        gy = tc.add(gy, by - 0.5);
        gx = tc.add(gx, bx * 8 - 0.5);
        Tile y0 = tc.floor(gy);
        Tile x0 = tc.floor(gx);
        Tile ty = tc.broadcast(tc.reshape(tc.sub(gy, y0), 8, 1), 8, 64);
        Tile tx = tc.broadcast(tc.reshape(tc.sub(gx, x0), 1, 64), 8, 64);
        Tile top = tc.reshape(tc.cast(tc.maximum(y0, 0.0), DType.S32), 8, 1);
        Tile bottom = tc.reshape(tc.cast(tc.minimum(tc.add(y0, 1.0), GH - 1), DType.S32), 8, 1);
        Tile left = tc.reshape(tc.cast(tc.maximum(x0, 0.0), DType.S32), 1, 64);
        Tile right = tc.reshape(tc.cast(tc.minimum(tc.add(x0, 1.0), GW - 1), DType.S32), 1, 64);
        TensorView gv = tc.view(glow, 3 * GH, GW);
        Tile r = blend(tc, gv, top, bottom, left, right, tx, ty);
        Tile g = blend(tc, gv, tc.add(top, GH), tc.add(bottom, GH), left, right, tx, ty);
        Tile b = blend(tc, gv, tc.add(top, 2 * GH), tc.add(bottom, 2 * GH), left, right, tx, ty);
        Tile halo = tc.concat(tc.concat(tc.reshape(r, 1, 512), tc.reshape(g, 1, 512), 0), tc.concat(tc.reshape(b, 1, 512), alpha, 0), 0);

        Tile light = tc.matmul(tc.partition(tc.view(colours, 4, 4), 4, 4).load(0, 0), tc.add(tc.mul(rgb, 1.15), tc.mul(halo, 0.75)));
        light = tc.maximum(light, 0.0);
        // 1 - exp(-x) keeps bright ink from clipping; the power is a display gamma with deep shadows.
        Tile shown = tc.exp(tc.mul(tc.log(tc.add(tc.sub(tc.full(DType.F32, 1.0, 4, 512), tc.exp(tc.mul(light, -1.0))), 1e-6)), 0.72));
        Tile bytes = tc.cast(tc.minimum(tc.add(tc.mul(shown, 255.0), 0.5), 255.0), DType.S32);
        Tile red = tc.extract(bytes, 1, 512, 0, 0);
        Tile green = tc.extract(bytes, 1, 512, 1, 0);
        Tile blue = tc.extract(bytes, 1, 512, 2, 0);
        Tile packed = tc.add(tc.add(tc.add(red, tc.mul(green, 256.0)), tc.mul(blue, 65536.0)), -16777216.0);
        tc.partition(tc.view(picture, H, W), 8, 64).store(tc.reshape(packed, 8, 64), by, bx);
    }

    private static Tile blend(TileContext tc, TensorView v, Tile top, Tile bottom, Tile left, Tile right, Tile tx, Tile ty) {
        Tile a = tc.gather(v, top, left);
        Tile b = tc.gather(v, top, right);
        Tile c = tc.gather(v, bottom, left);
        Tile d = tc.gather(v, bottom, right);
        Tile upper = tc.add(a, tc.mul(tc.sub(b, a), tx));
        Tile lower = tc.add(c, tc.mul(tc.sub(d, c), tx));
        return tc.add(upper, tc.mul(tc.sub(lower, upper), ty));
    }

    /** A colour matrix that deepens the two inks. */
    private static final FloatArray COLOURS = FloatArray.fromElements(1.25f, -0.10f, 0.02f, 0, -0.06f, 1.20f, -0.02f, 0, -0.02f, -0.02f, 1.2f, 0, 0, 0, 0, 1);

    /** A wide and a narrow Gaussian for each colour, as one 3 x 3 x 33 x 33 convolution filter. */
    private static FloatArray glowFilter() {
        FloatArray glowFilter = new FloatArray(9 * GLOW * GLOW);
        glowFilter.init(0);
        double sum = 0;
        double[] k = new double[GLOW * GLOW];
        for (int i = 0; i < k.length; i++) {
            double x = i % GLOW - GLOW / 2, y = i / GLOW - GLOW / 2, r2 = x * x + y * y;
            sum += k[i] = Math.exp(-r2 / (2 * 2.0 * 2.0)) + 0.10 * Math.exp(-r2 / (2 * 5.2 * 5.2));
        }
        for (int c = 0; c < 3; c++) {
            for (int i = 0; i < k.length; i++) {
                glowFilter.set((c * 3 + c) * k.length + i, (float) (k[i] / sum));
            }
        }
        return glowFilter;
    }
}
