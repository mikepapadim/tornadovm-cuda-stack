package stack.galaxy;

import static stack.galaxy.GalaxyKernels.*;
import static uk.ac.manchester.tornado.api.enums.DataTransferMode.EVERY_EXECUTION;
import static uk.ac.manchester.tornado.api.enums.DataTransferMode.FIRST_EXECUTION;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Random;

import stack.Gpu;
import stack.picture.Picture;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.TornadoExecutionResult;
import uk.ac.manchester.tornado.api.enums.ProfilerMode;
import uk.ac.manchester.tornado.api.tile.TileContext;
import uk.ac.manchester.tornado.api.types.HalfFloat;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.DoubleArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;
import uk.ac.manchester.tornado.api.types.arrays.LongArray;
import uk.ac.manchester.tornado.cublas.CuBlas;
import uk.ac.manchester.tornado.cublas.CuBlasLt;
import uk.ac.manchester.tornado.cudf.Cudf;
import uk.ac.manchester.tornado.cudf.enums.CudfAggregation;
import uk.ac.manchester.tornado.curand.CuRand;
import uk.ac.manchester.tornado.cusparse.Cusparse;
import uk.ac.manchester.tornado.cutlass.Cutlass;
import uk.ac.manchester.tornado.cuvs.CuVS;
import uk.ac.manchester.tornado.cuvs.CuVSAllNeighborsAlgo;
import uk.ac.manchester.tornado.cuvs.CuVSDistance;

/**
 * A map of 70,000 images that draws itself. Principal components and the neighbour graph are computed once; then
 * every frame runs a few steps of exact t-SNE (every image pushes every other) and paints the points.
 */
public final class Galaxy implements AutoCloseable {

    /** t-SNE steps per frame. */
    public static final int STEPS = 2;
    /** The height of the middle of the map in the picture; the title is above it. */
    static final float MIDDLE = 0.565f;
    private static final int N_T = 0, T = 1;

    public final IntArray picture = new IntArray(Picture.W * Picture.H);
    public final Map<String, Double> preparation = new LinkedHashMap<>();
    /** Four numbers per image: x, y, 1 for an image and 0 for padding, 0. */
    private final FloatArray y = new FloatArray(4 * NP);
    private final FloatArray controls = new FloatArray(CONTROLS);
    private final FloatArray loss = new FloatArray(1);
    private final byte[] labels;
    private final FloatArray vectors = new FloatArray(N * DIM);
    private final HalfFloatArray unit = new HalfFloatArray(N * DIM);
    private double captured, orthogonality, accuracy, purity;
    private int[] predicted;
    private TornadoExecutionPlan frame, search;
    private TornadoExecutionResult last;
    private int steps;
    private final boolean cudaGraph;
    private double zoom, centreX, centreY;

    private IntArray from, to, offsets;
    private FloatArray p;

    public Galaxy(Images images, boolean cudaGraph) throws Exception {
        this.cudaGraph = cudaGraph;
        this.labels = images.labels();
        principalComponents(images);
        neighbourGraph();
        attention();
        clusters();
        restart();
    }

    // ------------------------------------------------------------------------------------ once

    /** The 64 strongest components of the images, by subspace iteration. */
    private void principalComponents(Images images) throws Exception {
        double[] sum = new double[PIXELS];
        for (int i = 0; i < N * PIXELS; i++) {
            sum[i % PIXELS] += (images.pixels()[i] & 255) / 255.0;
        }
        FloatArray mean = new FloatArray(PIXELS);
        for (int i = 0; i < PIXELS; i++) {
            mean.set(i, (float) (sum[i] / N));
        }
        ByteArray pixels = ByteArray.fromArray(images.pixels());
        FloatArray x = new FloatArray(N * PIXELS), covariance = new FloatArray(PIXELS * PIXELS);
        HalfFloatArray half = new HalfFloatArray(N * PIXELS), halfBasis = new HalfFloatArray(PIXELS * DIM), components = new HalfFloatArray(N * DIM);
        FloatArray basis = new FloatArray(PIXELS * DIM), z = new FloatArray(PIXELS * DIM), gram = new FloatArray(DIM * DIM), lower = new FloatArray(DIM * DIM);

        // A row-major matrix is its own transpose in the column-major eyes of cuBLAS.
        TaskGraph g = new TaskGraph("pca").transferToDevice(FIRST_EXECUTION, pixels, mean) //
                .task("centre", GalaxyKernels::centre, new KernelContext(), pixels, mean, x, half) //
                .libraryTask("covariance", CuBlasLt::ltMatmulFP32, N_T, T, PIXELS, PIXELS, N, 1.0f / N, x, PIXELS, x, PIXELS, 0.0f, covariance, PIXELS) //
                .libraryTask("random", CuRand::generateNormal, basis, 0, PIXELS * DIM, 0.0f, 1.0f, 7L);
        GridScheduler grid = new GridScheduler("pca.centre", Gpu.threads(N * PIXELS, 256));
        for (int i = 0; i < 12; i++) {
            g.libraryTask("multiply" + i, CuBlas::cublasSgemm, N_T, N_T, DIM, PIXELS, PIXELS, 1.0f, basis, DIM, covariance, PIXELS, 0.0f, z, DIM) //
                    .libraryTask("gram" + i, CuBlas::cublasSgemm, N_T, T, DIM, DIM, PIXELS, 1.0f, z, DIM, z, DIM, 0.0f, gram, DIM) //
                    .task("factor" + i, GalaxyKernels::factor, new TileContext(), gram, lower) //
                    .task("orthogonalise" + i, GalaxyKernels::orthogonalise, new TileContext(), z, lower, basis);
            grid.addWorkerGrid("pca.factor" + i, Gpu.blocks(1));
            grid.addWorkerGrid("pca.orthogonalise" + i, Gpu.blocks(PIXELS / 16));
        }
        g.task("half", GalaxyKernels::toHalf, new KernelContext(), basis, halfBasis) //
                .libraryTask("embed", Cutlass::cutlassHgemm, N, DIM, PIXELS, 1.0f, half, halfBasis, 0.0f, components) //
                .task("unpack", GalaxyKernels::unpack, new KernelContext(), components, vectors, unit) //
                .transferToHost(EVERY_EXECUTION, vectors, unit, basis, covariance);
        grid.addWorkerGrid("pca.half", Gpu.threads(PIXELS * DIM, 256));
        grid.addWorkerGrid("pca.unpack", Gpu.threads(N, 128));
        preparation.putAll(merged(Gpu.run(g, grid, 1)));

        // Checks: B^T B = I, and the share of the variance that B keeps.
        double kept = 0, all = 0;
        for (int i = 0; i < PIXELS; i++) {
            all += covariance.get(i * PIXELS + i);
        }
        for (int a = 0; a < DIM; a++) {
            for (int b = a; b < DIM; b++) {
                double dot = 0;
                for (int i = 0; i < PIXELS; i++) {
                    dot += (double) basis.get(i * DIM + a) * basis.get(i * DIM + b);
                }
                orthogonality = Math.max(orthogonality, Math.abs(dot - (a == b ? 1 : 0)));
            }
        }
        for (int i = 0; i < N * DIM; i++) {
            kept += (double) vectors.get(i) * vectors.get(i) / N;
        }
        captured = kept / all;
    }

    /** cuVS finds the neighbours, a kernel weighs them, cuDF merges the two directions of every edge and sorts them. */
    private void neighbourGraph() throws Exception {
        int half = 2 * N * K;
        LongArray ids = new LongArray(N * K), keys = new LongArray(half), merged = new LongArray(half);
        FloatArray distances = new FloatArray(N * K);
        DoubleArray values = new DoubleArray(half), sums = new DoubleArray(half);
        IntArray count = new IntArray(1);
        TaskGraph g = new TaskGraph("graph").transferToDevice(FIRST_EXECUTION, vectors) //
                .libraryTask("neighbours", CuVS::allNeighbors, vectors, N, DIM, K, CuVSAllNeighborsAlgo.BRUTE_FORCE.value(), CuVSDistance.L2_EXPANDED.value(), ids, distances) //
                .task("weights", GalaxyKernels::weights, new KernelContext(), ids, distances, keys, values, (float) Math.log(16)) //
                .libraryTask("merge", Cudf::groupAggregateLongs, new int[] { half, 1, 1 }, CudfAggregation.SUM.code(), keys, values, half, merged, sums, count) //
                .transferToHost(EVERY_EXECUTION, merged, sums, count);
        preparation.putAll(merged(Gpu.run(g, new GridScheduler("graph.weights", Gpu.threads(N, 128)), 1)));

        int edges = count.get(0);
        IntArray order = new IntArray(half);
        TaskGraph s = new TaskGraph("sort").transferToDevice(FIRST_EXECUTION, merged) //
                .libraryTask("order", Cudf::sortedOrderLongs, new int[] { edges, 1 }, merged, half, order).transferToHost(EVERY_EXECUTION, order);
        preparation.putAll(merged(Gpu.run(s, null, 1)));

        from = new IntArray(edges);
        to = new IntArray(edges);
        p = new FloatArray(edges);
        offsets = new IntArray(N + 1);
        offsets.init(0);
        double total = 0;
        for (int e = 0; e < edges; e++) {
            long key = merged.get(order.get(e));
            from.set(e, (int) (key / N));
            to.set(e, (int) (key % N));
            p.set(e, (float) sums.get(order.get(e)));
            offsets.set((int) (key / N) + 1, e + 1);
            total += sums.get(order.get(e));
        }
        if (Math.abs(total - 1) > 1e-4) {
            throw new IllegalStateException("the edge weights sum to " + total + ", not 1");
        }
    }

    /** Predicts the class of the 10,000 test images and compares with the real one. */
    private void attention() throws Exception {
        HalfFloatArray vote = new HalfFloatArray(TRAIN * CLASSES);
        for (int i = 0; i < TRAIN * CLASSES; i++) {
            vote.set(i, new HalfFloat(labels[i / CLASSES] == i % CLASSES ? 1 : 0));
        }
        FloatArray votes = new FloatArray(TEST * CLASSES);
        TaskGraph g = new TaskGraph("attention").transferToDevice(FIRST_EXECUTION, unit, vote) //
                .task("vote", GalaxyKernels::vote, new TileContext(), unit, vote, votes, 60.0f).transferToHost(EVERY_EXECUTION, votes);
        preparation.putAll(merged(Gpu.run(g, new GridScheduler("attention.vote", Gpu.blocks(TEST / 16)), 2)));
        predicted = new int[TEST];
        int right = 0;
        for (int i = 0; i < TEST; i++) {
            for (int c = 1; c < CLASSES; c++) {
                if (votes.get(i * CLASSES + c) > votes.get(i * CLASSES + predicted[i])) {
                    predicted[i] = c;
                }
            }
            right += predicted[i] == labels[TRAIN + i] ? 1 : 0;
        }
        accuracy = right / (double) TEST;
    }

    /** k-means without labels, then a cuDF group-by counts which classes each cluster holds. */
    private void clusters() throws Exception {
        int k = 10;
        FloatArray centres = new FloatArray(k * DIM);
        IntArray cluster = new IntArray(N), pair = new IntArray(N), label = new IntArray(N), outPair = new IntArray(N), groups = new IntArray(1);
        DoubleArray ones = new DoubleArray(N), counts = new DoubleArray(N);
        ones.init(1);
        for (int i = 0; i < N; i++) {
            label.set(i, labels[i]);
        }
        TaskGraph g = new TaskGraph("clusters").transferToDevice(FIRST_EXECUTION, vectors, label, ones) //
                .libraryTask("kmeans", CuVS::kmeansFit, vectors, N, DIM, k, 100, centres) //
                .libraryTask("assign", CuVS::kmeansPredict, vectors, N, DIM, centres, k, cluster) //
                .task("pair", Galaxy::pair, new KernelContext(), cluster, label, pair) //
                .libraryTask("count", Cudf::groupAggregate, N, 1, CudfAggregation.SUM.code(), pair, ones, outPair, counts, groups) //
                .transferToHost(EVERY_EXECUTION, outPair, counts, groups);
        preparation.putAll(merged(Gpu.run(g, new GridScheduler("clusters.pair", Gpu.threads(N, 128)), 1)));
        double[] largest = new double[k];
        for (int i = 0; i < groups.get(0); i++) {
            int c = outPair.get(i) / CLASSES;
            largest[c] = Math.max(largest[c], counts.get(i));
        }
        purity = Arrays.stream(largest).sum() / N;
    }

    static void pair(KernelContext ctx, IntArray cluster, IntArray label, IntArray out) {
        int i = ctx.globalIdx;
        if (i < N) {
            out.set(i, cluster.get(i) * CLASSES + label.get(i));
        }
    }

    // ------------------------------------------------------------------------------------ every frame

    /** Back to noise: every image at a random place. */
    public void restart() throws Exception {
        if (frame != null) {
            frame.close();
        }
        Random r = new Random(3);
        for (int i = 0; i < NP; i++) {
            y.set(4 * i, i < N ? (float) r.nextGaussian() * 1e-2f : 0);
            y.set(4 * i + 1, i < N ? (float) r.nextGaussian() * 1e-2f : 0);
            y.set(4 * i + 2, i < N ? 1 : 0);
            y.set(4 * i + 3, 0);
        }
        steps = 0;
        zoom = 0;
        frame = framePlan();
    }

    private TornadoExecutionPlan framePlan() {
        int edges = from.getSize(), pixels = Picture.W * Picture.H;
        FloatArray pull = new FloatArray(edges), share = new FloatArray(edges), ones = new FloatArray(edges);
        FloatArray pulled = new FloatArray(4 * N), push = new FloatArray(2 * NP), mass = new FloatArray(NP), z = new FloatArray(1);
        FloatArray speed = new FloatArray(2 * N), gain = new FloatArray(2 * N), light = new FloatArray(3 * pixels);
        IntArray sums = new IntArray(3 * pixels), label = new IntArray(N);
        ones.init(1);
        speed.init(0);
        gain.init(1);
        z.init(1e9f);
        for (int i = 0; i < N; i++) {
            label.set(i, labels[i]);
        }
        TaskGraph g = new TaskGraph("map").transferToDevice(FIRST_EXECUTION, from, to, offsets, p, ones, y, speed, gain, z, label, PALETTE) //
                .transferToDevice(EVERY_EXECUTION, controls);
        GridScheduler grid = new GridScheduler();
        for (int s = 0; s < STEPS; s++) {
            g.task("pull" + s, GalaxyKernels::pulls, new KernelContext(), from, to, p, y, z, pull, share, edges) //
                    .libraryTask("gather" + s, Cusparse::cusparseSpMM, N, N, 4, edges, offsets, to, pull, y, pulled);
            g.task("push" + s, GalaxyKernels::push, new KernelContext(), y, push, mass);
            grid.addWorkerGrid("map.push" + s, Gpu.threads(NP, 128));
            g.libraryTask("total" + s, CuBlas::cublasSasum, NP, mass, 1, z) //
                    .task("move" + s, GalaxyKernels::move, new KernelContext(), y, pulled, push, z, speed, gain, controls);
            grid.addWorkerGrid("map.pull" + s, Gpu.threads(edges, 128));
            grid.addWorkerGrid("map.move" + s, Gpu.threads(N, 128));
        }
        g.libraryTask("loss", CuBlas::cublasSdot, edges, share, 1, ones, 1, loss) //
                .task("darken", GalaxyKernels::darken, new KernelContext(), sums) //
                .task("shine", GalaxyKernels::shine, new KernelContext(), y, label, PALETTE, controls, sums) //
                .task("expose", GalaxyKernels::expose, new KernelContext(), sums, light);
        grid.addWorkerGrid("map.darken", Gpu.threads(3 * pixels, 256));
        grid.addWorkerGrid("map.shine", Gpu.threads(N, 128));
        grid.addWorkerGrid("map.expose", Gpu.threads(3 * pixels, 256));
        Picture painter = new Picture();
        painter.addTo(g, light, picture);
        painter.addTo(grid, "map");
        g.transferToHost(EVERY_EXECUTION, picture, y, loss);
        TornadoExecutionPlan plan = new TornadoExecutionPlan(g.snapshot());
        plan.withGridScheduler(grid);
        if (cudaGraph) {
            plan.withCUDAGraph();
        } else {
            plan.withProfiler(ProfilerMode.SILENT);
        }
        return plan;
    }

    public void step() throws Exception {
        boolean early = steps < 250;
        controls.set(MOMENTUM, early ? 0.5f : 0.8f);
        controls.set(EXAGGERATION, early ? 12 : 1);
        controls.set(RATE, N / 12.0f);
        camera();
        last = frame.execute();
        steps += STEPS;
    }

    /** Follows the cloud smoothly so that it fills the picture. */
    private void camera() {
        double[] xs = new double[N / 7], ys = new double[N / 7];
        for (int i = 0; i < xs.length; i++) {
            xs[i] = y.get(28 * i);
            ys[i] = y.get(28 * i + 1);
        }
        Arrays.sort(xs);
        Arrays.sort(ys);
        int a = xs.length / 200, b = xs.length - 1 - a;
        double fit = Math.min(Picture.W * 0.80 / (xs[b] - xs[a]), Picture.H * 0.74 / (ys[b] - ys[a]));
        double follow = zoom == 0 ? 1 : fit < zoom ? 0.6 : 0.15; // quick when the map outgrows the picture
        zoom = zoom == 0 ? fit : Math.exp(Math.log(zoom) + follow * (Math.log(fit) - Math.log(zoom)));
        centreX += follow * ((xs[a] + xs[b]) / 2 - centreX);
        centreY += follow * ((ys[a] + ys[b]) / 2 - centreY);
        controls.set(CENTER_X, (float) centreX);
        controls.set(CENTER_Y, (float) centreY);
        controls.set(ZOOM, (float) zoom);
        controls.set(LIGHT, 0.5f);
    }

    // ------------------------------------------------------------------------------------ questions

    /** The image drawn nearest to a place in the picture. */
    public int at(double px, double py) {
        double wx = (px - Picture.W * 0.5) / zoom + centreX, wy = (py - Picture.H * MIDDLE) / zoom + centreY, best = Double.MAX_VALUE;
        int found = 0;
        for (int i = 0; i < N; i++) {
            double d = Math.hypot(y.get(4 * i) - wx, y.get(4 * i + 1) - wy);
            if (d < best) {
                best = d;
                found = i;
            }
        }
        return found;
    }

    /** Where the name of a class belongs: at the image with most of its class around it, in the largest island. */
    public double[] middle(int c) {
        int count = 400;
        double[][] at = new double[count][];
        for (int i = 0, n = 0; n < count; i++) {
            if (labels[i] == c) {
                at[n++] = place(i);
            }
        }
        double[] best = at[0];
        double most = -1;
        for (double[] a : at) {
            double near = 0;
            for (double[] b : at) {
                double dx = a[0] - b[0], dy = a[1] - b[1];
                near += Math.exp(-(dx * dx + dy * dy) / (2 * 70 * 70));
            }
            if (near > most) {
                most = near;
                best = a;
            }
        }
        return best;
    }

    /** Where an image is on the map, in the units of t-SNE. */
    public float[] position(int i) {
        return new float[] { y.get(4 * i), y.get(4 * i + 1) };
    }

    /** Where an image is drawn. */
    public double[] place(int i) {
        return new double[] { (y.get(4 * i) - centreX) * zoom + Picture.W * 0.5, (y.get(4 * i + 1) - centreY) * zoom + Picture.H * MIDDLE };
    }

    private final FloatArray query = new FloatArray(DIM), nearDistance = new FloatArray(9);
    private final LongArray near = new LongArray(9);

    /** The eight most similar images, by an exact search with cuVS. */
    public int[] similar(int image) throws Exception {
        if (search == null) {
            search = new TornadoExecutionPlan(new TaskGraph("search").transferToDevice(FIRST_EXECUTION, vectors).transferToDevice(EVERY_EXECUTION, query) //
                    .libraryTask("knn", CuVS::bruteForceKnn, vectors, N, DIM, query, 1, 9, CuVSDistance.L2_EXPANDED.value(), near, nearDistance) //
                    .transferToHost(EVERY_EXECUTION, near, nearDistance).snapshot());
        }
        for (int d = 0; d < DIM; d++) {
            query.set(d, vectors.get(image * DIM + d));
        }
        search.execute();
        int[] found = new int[8];
        for (int k = 0, n = 0; k < 9 && n < 8; k++) {
            if (near.get(k) != image) {
                found[n++] = (int) near.get(k);
            }
        }
        return found;
    }

    /** How often an image's nearest neighbour on the map has the same class: random placement gives 0.10. */
    public double mapAgreement() {
        int same = 0, asked = 0;
        for (int i = 0; i < N; i += 97, asked++) {
            double best = Double.MAX_VALUE;
            int nearest = 0;
            for (int j = 0; j < N; j++) {
                double dx = y.get(4 * i) - y.get(4 * j), dy = y.get(4 * i + 1) - y.get(4 * j + 1), d = dx * dx + dy * dy;
                if (j != i && d < best) {
                    best = d;
                    nearest = j;
                }
            }
            same += labels[i] == labels[nearest] ? 1 : 0;
        }
        return same / (double) asked;
    }

    public Map<String, Double> stages() {
        return cudaGraph ? Map.of() : merged(Gpu.taskMicros(last));
    }

    /** Adds up tasks that differ only in a trailing number: push0 and push1 become push. */
    private static Map<String, Double> merged(Map<String, Double> tasks) {
        Map<String, Double> out = new LinkedHashMap<>();
        tasks.forEach((k, v) -> out.merge(k.replaceAll("\\d+$", ""), v, Double::sum));
        return out;
    }

    public int steps() {
        return steps;
    }

    public int edges() {
        return from.getSize();
    }

    /** Kullback-Leibler divergence between the neighbourhoods of the images and those on the map. */
    public double loss() {
        return loss.get(0);
    }

    public double accuracy() {
        return accuracy;
    }

    public double captured() {
        return captured;
    }

    public double orthogonality() {
        return orthogonality;
    }

    public double purity() {
        return purity;
    }

    public boolean isTest(int image) {
        return image >= TRAIN;
    }

    public int predicted(int testImage) {
        return predicted[testImage - TRAIN];
    }

    private static final FloatArray PALETTE = FloatArray.fromElements( //
            1.00f, 0.45f, 0.05f, // T-shirt: orange
            0.10f, 0.55f, 1.00f, // Trouser: blue
            0.95f, 0.12f, 0.25f, // Pullover: red
            0.95f, 0.80f, 0.10f, // Dress: yellow
            0.80f, 0.15f, 0.90f, // Coat: purple
            0.10f, 0.95f, 0.75f, // Sandal: turquoise
            1.00f, 0.35f, 0.55f, // Shirt: pink
            0.35f, 1.00f, 0.10f, // Sneaker: green
            0.55f, 0.60f, 0.85f, // Bag: grey blue
            0.15f, 0.75f, 0.25f); // Ankle boot: dark green

    /** Class colours for the page, 0 to 255. */
    public static int[] colour(int c) {
        return new int[] { (int) (255 * PALETTE.get(3 * c)), (int) (255 * PALETTE.get(3 * c + 1)), (int) (255 * PALETTE.get(3 * c + 2)) };
    }

    @Override
    public void close() throws Exception {
        frame.close();
        if (search != null) {
            search.close();
        }
    }
}
