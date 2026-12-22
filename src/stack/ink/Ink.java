package stack.ink;

import static stack.ink.InkKernels.*;
import static uk.ac.manchester.tornado.api.enums.DataTransferMode.EVERY_EXECUTION;
import static uk.ac.manchester.tornado.api.enums.DataTransferMode.FIRST_EXECUTION;

import java.awt.Font;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.font.TextLayout;
import java.awt.geom.AffineTransform;
import java.awt.image.BufferedImage;
import java.awt.image.DataBufferByte;
import java.util.LinkedHashMap;
import java.util.Map;

import stack.Gpu;
import stack.picture.Picture;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.TornadoExecutionResult;
import uk.ac.manchester.tornado.api.enums.ProfilerMode;
import uk.ac.manchester.tornado.api.tile.TileContext;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;
import uk.ac.manchester.tornado.cublas.CuBlas;
import uk.ac.manchester.tornado.cufft.CuFft;
import uk.ac.manchester.tornado.curand.CuRand;

/**
 * Two words of ink in a real fluid: 2048 x 1024 cells, one task graph per frame. Java kernels, CUDA Tile kernels
 * and NVIDIA libraries take turns on the same device buffers. Only the control values go to the GPU, and only the
 * finished picture, the motion arrows and the energy come back.
 */
public final class Ink implements AutoCloseable {

    private final FloatArray controls = new FloatArray(CONTROLS);
    private final FloatArray noise = new FloatArray(2 * SW * SH), stir = new FloatArray(2 * SW * SH);
    private final FloatArray velocity = new FloatArray(2 * W * H);
    private final FloatArray ink = new FloatArray(3 * W * H);
    private final String text;
    public final IntArray picture = new IntArray(W * H);
    public final FloatArray flow = new FloatArray(4 * PATCHES);
    private final FloatArray energy = new FloatArray(1);

    private final TornadoExecutionPlan stirring;
    private TornadoExecutionPlan frame;
    private TornadoExecutionPlan audit;
    private final FloatArray divergenceNorm = new FloatArray(1), gradientNorm = new FloatArray(1);
    private TornadoExecutionResult last;
    private boolean cudaGraph;
    private long frames;

    public Ink(boolean cudaGraph) throws Exception {
        this(cudaGraph, "JAVA CUDA");
    }

    /** One or two words, separated by a space. */
    public Ink(boolean cudaGraph, String text) throws Exception {
        this.text = text;
        this.cudaGraph = cudaGraph;
        noise.init(0);
        stir.init(0);
        velocity.init(0);
        FloatArray start = words(text);
        for (int i = 0; i < ink.getSize(); i++) {
            ink.set(i, start.get(i));
        }
        controls.init(0);
        controls.set(FADE, 1);

        // cuRAND stays outside the frame's graph: a recorded CUDA graph would replay the same random numbers.
        TaskGraph s = new TaskGraph("stir").transferToDevice(FIRST_EXECUTION, stir) //
                .libraryTask("random", CuRand::generateNormal, noise, 0, noise.getSize(), 0.0f, 1.0f) //
                .task("smooth", InkKernels::smoothNoise, new KernelContext(), noise, stir) //
                .transferToHost(EVERY_EXECUTION, stir);
        stirring = new TornadoExecutionPlan(s.snapshot());
        stirring.withGridScheduler(new GridScheduler("stir.smooth", Gpu.threads(stir.getSize(), 64)));
        frame = framePlan();
    }

    /** Everything that happens in one frame. */
    private TornadoExecutionPlan framePlan() {
        FloatArray pushed = new FloatArray(2 * W * H), spectrum = new FloatArray(2 * W * H), free = new FloatArray(2 * W * H);
        FloatArray half = new FloatArray(3 * W * H), words = words(text);
        Picture painter = new Picture();
        FloatArray before = new FloatArray(MW * MH), after = new FloatArray(MW * MH);
        FloatArray a = new FloatArray(PATCHES * 64 * 2), b = new FloatArray(PATCHES * 64);
        KernelContext threads = new KernelContext();
        TileContext tiles = new TileContext();

        TaskGraph g = new TaskGraph("ink") //
                .transferToDevice(FIRST_EXECUTION, velocity, ink, words) //
                .transferToDevice(EVERY_EXECUTION, controls, stir) //
                // the flow
                .task("push", InkKernels::moveVelocity, threads, velocity, stir, controls, pushed) //
                .libraryTask("fft", CuFft::cufftForward2dC2C, pushed, spectrum, H, W) //
                .task("project", InkKernels::project, tiles, spectrum, free) //
                .libraryTask("ifft", CuFft::cufftInverse2dC2C, free, velocity, H, W) //
                .libraryTask("energy", CuBlas::cublasSdot, 2 * W * H, velocity, 1, velocity, 1, energy) //
                // the ink, in two half steps, and its motion as a camera would see it
                .task("before", InkKernels::brightness, threads, ink, before) //
                .task("ink1", InkKernels::moveInk, threads, ink, velocity, words, controls, half) //
                .task("ink2", InkKernels::moveInk, threads, half, velocity, words, controls, ink) //
                .task("after", InkKernels::brightness, threads, ink, after) //
                .task("equations", InkKernels::equations, threads, before, after, a, b) //
                .task("motion", InkKernels::motion, tiles, a, b, flow);
        painter.addTo(g, ink, picture);
        g.transferToHost(EVERY_EXECUTION, picture, flow, energy);

        GridScheduler grid = new GridScheduler();
        for (String t : new String[] { "push", "ink1", "ink2" }) {
            grid.addWorkerGrid("ink." + t, Gpu.threads(W, H, 32, 8));
        }
        for (String t : new String[] { "before", "after", "equations" }) {
            grid.addWorkerGrid("ink." + t, Gpu.threads(MW, MH, 32, 8));
        }
        painter.addTo(grid, "ink");
        grid.addWorkerGrid("ink.project", Gpu.blocks(W / 64, H / 8));
        grid.addWorkerGrid("ink.motion", Gpu.blocks(PATCHES));
        TornadoExecutionPlan plan = new TornadoExecutionPlan(g.snapshot());
        plan.withGridScheduler(grid);
        if (cudaGraph) {
            plan.withCUDAGraph();
        } else {
            plan.withProfiler(ProfilerMode.SILENT);
        }
        return plan;
    }

    /**
     * One frame.
     *
     * @param mouse  position and push in cells: x, y, dx, dy
     * @param source how strongly the words feed new ink into the flow
     * @param stirBy strength of the random stirring
     */
    public void step(float[] mouse, float source, float fade, float stirBy) throws Exception {
        stirring.execute();
        for (int i = 0; i < 4; i++) {
            controls.set(MOUSE_X + i, mouse[i]);
        }
        controls.set(SOURCE, source);
        controls.set(FADE, fade);
        controls.set(STIR, stirBy);
        last = frame.execute();
        frames++;
    }

    /** GPU microseconds of each stage in the last frame; empty while a recorded CUDA graph runs as one launch. */
    public Map<String, Double> stages() {
        return cudaGraph ? Map.of() : new LinkedHashMap<>(Gpu.taskMicros(last));
    }

    public double energy() {
        return energy.get(0) / 2;
    }

    public boolean usesCudaGraph() {
        return cudaGraph;
    }

    /** Switches between launching every task and replaying one recorded CUDA graph. The fluid carries on. */
    public void useCudaGraph(boolean on) throws Exception {
        if (on != cudaGraph) {
            last.transferToHost(velocity, ink);
            frame.close();
            cudaGraph = on;
            frame = framePlan();
        }
    }

    /** Size of the divergence relative to the velocity gradient: about 1e-6 for a correct projection in FP32. */
    public double divergence() throws Exception {
        last.transferToHost(velocity);
        if (audit == null) {
            FloatArray spectrum = new FloatArray(2 * W * H), d = new FloatArray(2 * W * H), n = new FloatArray(2 * W * H);
            TaskGraph g = new TaskGraph("audit").transferToDevice(EVERY_EXECUTION, velocity) //
                    .libraryTask("fft", CuFft::cufftForward2dC2C, velocity, spectrum, H, W) //
                    .task("divergence", InkKernels::divergence, new KernelContext(), spectrum, d, n) //
                    .libraryTask("dnorm", CuBlas::cublasSnrm2, 2 * W * H, d, 1, divergenceNorm) //
                    .libraryTask("gnorm", CuBlas::cublasSnrm2, 2 * W * H, n, 1, gradientNorm) //
                    .transferToHost(EVERY_EXECUTION, divergenceNorm, gradientNorm);
            audit = new TornadoExecutionPlan(g.snapshot());
            audit.withGridScheduler(new GridScheduler("audit.divergence", Gpu.threads(W, H, 32, 8)));
        }
        audit.execute();
        return divergenceNorm.get(0) / gradientNorm.get(0);
    }

    /**
     * How well the motion read from the pictures matches the flow that made them: the mean cosine between the two
     * directions, over patches that have ink with enough texture and that really move.
     */
    public double motionAgreement() {
        last.transferToHost(velocity);
        double sum = 0;
        int n = 0;
        for (int p = 0; p < PATCHES; p++) {
            int cx = (p % (MW / P)) * P * 4 + 16, cy = p / (MW / P) * P * 4 + 16;
            double u = 0, v = 0;
            for (int j = -12; j <= 12; j += 4) {
                for (int i = -12; i <= 12; i += 4) {
                    int at = (cy + j) * W + cx + i;
                    u += velocity.get(2 * at) / 49;
                    v += velocity.get(2 * at + 1) / 49;
                }
            }
            double fu = flow.get(4 * p), fv = flow.get(4 * p + 1);
            double size = Math.hypot(u, v), found = Math.hypot(fu, fv);
            if (size > 1 && trusted(p)) {
                sum += (u * fu + v * fv) / (size * found);
                n++;
            }
        }
        return n == 0 ? 0 : sum / n;
    }

    /** A patch with edges in only one direction shows only part of its motion, so it gets no arrow. */
    public boolean trusted(int patch) {
        double det = flow.get(4 * patch + 2), trace = flow.get(4 * patch + 3);
        return trace > 0.05 && 4 * det / (trace * trace) > 0.25;
    }

    public long frames() {
        return frames;
    }

    // ------------------------------------------------------------------------------------ constants

    /** The first word in orange and the second in green, or one word that runs from orange to green. Drawn with Java 2D. */
    private static FloatArray words(String text) {
        FloatArray out = new FloatArray(3 * W * H);
        out.init(0);
        float[][][] colour = { { { 3.0f, 1.25f, 0.12f }, { 2.6f, 0.22f, 0.10f } }, // gold to red
                { { 0.95f, 2.6f, 0.05f }, { 0.04f, 1.7f, 0.42f } } }; // lime to emerald
        String[] word = text.strip().split("\\s+", 2);
        for (int t = 0; t < word.length; t++) {
            BufferedImage image = new BufferedImage(W, H, BufferedImage.TYPE_BYTE_GRAY);
            Graphics2D g = image.createGraphics();
            g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
            var layout = new TextLayout(word[t], new Font(Font.SANS_SERIF, Font.BOLD, 400), g.getFontRenderContext());
            var box = layout.getBounds();
            double scale = Math.min((word.length == 1 ? 1700 : 860) / box.getWidth(), 420 / box.getHeight());
            var place = AffineTransform.getTranslateInstance(W * (word.length == 1 ? 0.5 : t == 0 ? 0.25 : 0.75), H * 0.5);
            place.scale(scale, scale);
            place.translate(-box.getCenterX(), -box.getCenterY());
            g.fill(layout.getOutline(place));
            g.dispose();
            byte[] pixels = ((DataBufferByte) image.getRaster().getDataBuffer()).getData();
            double half = Math.max(60, box.getHeight() * scale * 0.5);
            for (int i = 0; i < W * H; i++) {
                float ink = (pixels[i] & 255) / 255.0f;
                if (ink > 0) {
                    // Each word shades from top to bottom and carries fine stripes, which the flow draws out into threads.
                    double y = (i / W - H * 0.5) / half, x = i % W;
                    double stripe = 0.62 + 0.38 * Math.sin(x * 0.23 + 2.2 * Math.sin(y * 2.4));
                    double shade = Math.clamp(0.5 + 0.5 * y, 0, 1), green = word.length == 1 ? Math.clamp(x / W * 1.6 - 0.3, 0, 1) : t;
                    for (int c = 0; c < 3; c++) {
                        double orange = colour[0][0][c] * (1 - shade) + colour[0][1][c] * shade, lime = colour[1][0][c] * (1 - shade) + colour[1][1][c] * shade;
                        out.set(c * W * H + i, (float) (ink * stripe * (orange * (1 - green) + lime * green)));
                    }
                }
            }
        }
        return out;
    }

    @Override
    public void close() throws Exception {
        stirring.close();
        frame.close();
        if (audit != null) {
            audit.close();
        }
    }
}
