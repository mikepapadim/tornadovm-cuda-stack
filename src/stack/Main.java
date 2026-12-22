package stack;

import java.awt.image.BufferedImage;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.stream.Collectors;

import javax.imageio.ImageIO;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;

import stack.galaxy.Galaxy;
import stack.galaxy.Images;
import stack.ink.Ink;
import stack.ink.Motion;
import stack.picture.Picture;
import uk.ac.manchester.tornado.api.runtime.TornadoRuntimeProvider;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/**
 * The live page. The browser asks for one frame after another; each request runs one frame on the GPU and answers
 * with the numbers (JSON) and the picture. One thread owns the GPU. The server listens on this machine only.
 */
public class Main {

    private static final Path ROOT = Path.of(System.getProperty("stack.root", "."));
    private static final Map<String, String> TYPES = Map.of("html", "text/html; charset=utf-8", "js", "text/javascript; charset=utf-8", "css", "text/css; charset=utf-8", "svg", "image/svg+xml", "png", "image/png");
    /** The words come back every eight seconds. */
    private static final int CYCLE = 480;

    private final ExecutorService gpu = Executors.newSingleThreadExecutor(Thread.ofPlatform().name("gpu").factory());
    private final String device = TornadoRuntimeProvider.getTornadoRuntime().getDefaultDevice().getDescription().replaceAll("NVIDIA |GeForce |CL_DEVICE_TYPE.*", "").strip();
    private Images images;
    private Ink ink;
    private Galaxy galaxy;
    private int inkFrame;
    private double divergence, agreement;
    private Map<String, Double> inkStages = Map.of(), mapStages = Map.of();
    private double inkMillis, mapMillis;

    public static void main(String[] args) throws Exception {
        int port = args.length > 0 ? Integer.parseInt(args[0]) : 8080;
        Main main = new Main();
        if (Cells.isCuda()) {
            System.out.println("Compiling the ink simulation ...");
            main.gpu.submit(() -> main.ink = new Ink(false)).get();
            main.onGpu(() -> main.inkFrame(new HashMap<>(), true));
            Path data = ROOT.resolve("work/data");
            if (Files.isDirectory(data)) {
                System.out.println("Reading 70,000 images, finding their neighbours ...");
                main.images = Images.load(data);
                main.gpu.submit(() -> main.galaxy = new Galaxy(main.images, false)).get();
            }
        } else {
            System.out.println("Non-CUDA backend (" + main.device + "): serving the checked stack view.");
        }
        HttpServer server = HttpServer.create(new InetSocketAddress(InetAddress.getLoopbackAddress(), port), 0);
        server.setExecutor(Executors.newVirtualThreadPerTaskExecutor());
        server.createContext("/", main::handle);
        server.start();
        System.out.printf("%n  Open http://localhost:%d%n%n", port);
    }

    private <T> T onGpu(Callable<T> work) throws Exception {
        try {
            return gpu.submit(work).get();
        } catch (ExecutionException e) {
            throw e.getCause() instanceof Exception c ? c : e;
        }
    }

    private void handle(HttpExchange exchange) throws IOException {
        try (exchange) {
            Map<String, String> q = query(exchange);
            try {
                switch (exchange.getRequestURI().getPath()) {
                    case "/about" -> send(exchange, "application/json", about().getBytes(StandardCharsets.UTF_8));
                    case "/ink" -> {
                        if (ink == null) {
                            sendUnsupported(exchange, "ink requires CUDA");
                        } else {
                            send(exchange, "application/octet-stream", onGpu(() -> inkFrame(q, false)));
                        }
                    }
                    case "/galaxy" -> {
                        if (galaxy == null) {
                            sendUnsupported(exchange, "galaxy requires CUDA and Fashion-MNIST");
                        } else {
                            send(exchange, "application/octet-stream", onGpu(() -> galaxyFrame(q)));
                        }
                    }
                    case "/similar" -> {
                        if (galaxy == null) {
                            sendUnsupported(exchange, "similar requires CUDA and Fashion-MNIST");
                        } else {
                            send(exchange, "application/json", onGpu(() -> similar(q)).getBytes(StandardCharsets.UTF_8));
                        }
                    }
                    case "/image" -> {
                        if (images == null) {
                            sendUnsupported(exchange, "image requires Fashion-MNIST");
                        } else {
                            send(exchange, "image/png", thumbnail(Integer.parseInt(q.get("id"))));
                        }
                    }
                    case "/cell" -> send(exchange, "application/json", onGpu(() -> cell(q.get("id"))).getBytes(StandardCharsets.UTF_8));
                    default -> file(exchange);
                }
            } catch (IOException e) {
                // The browser went away in the middle of a frame.
            } catch (Exception e) {
                e.printStackTrace();
                exchange.sendResponseHeaders(500, -1);
            }
        }
    }

    // ------------------------------------------------------------------------------------ frames

    private byte[] inkFrame(Map<String, String> q, boolean audit) throws Exception {
        if (q.containsKey("graph")) {
            ink.useCudaGraph(q.get("graph").equals("1"));
        }
        if (q.containsKey("words")) {
            String words = q.get("words").replaceAll("[^\\p{L}\\p{N}\\p{P}\\p{S} ]", "").strip();
            boolean graph = ink.usesCudaGraph();
            ink.close();
            ink = new Ink(graph, words.isEmpty() ? "JAVA CUDA" : words.substring(0, Math.min(24, words.length())));
            inkFrame = 0;
            inkMillis = 0;
        }
        if (q.containsKey("restart")) {
            inkFrame = 0;
        }
        int at = inkFrame++ % CYCLE;
        boolean words = at < 75;
        float[] mouse = { number(q, "x"), number(q, "y"), number(q, "dx"), number(q, "dy") };
        long start = System.nanoTime();
        ink.step(mouse, words ? 0.075f : 0, words ? 0.925f : 0.9993f, 0.05f);
        // The first frames also compile the kernels; their time is not a frame time.
        inkMillis = audit || inkFrame < 5 ? 0 : smooth(inkMillis, (System.nanoTime() - start) / 1e6);
        if (!ink.usesCudaGraph()) {
            inkStages = ink.stages();
        }
        if (audit || inkFrame % 60 == 0) {
            divergence = ink.divergence();
            agreement = ink.motionAgreement();
        }
        String arrows = q.containsKey("arrows") ? Motion.arrows(ink) : "[]";
        String json = "{\"stages\":%s,\"ms\":%.3f,\"graph\":%b,\"divergence\":%.3g,\"agreement\":%.3f,\"energy\":%.4g,\"arrows\":%s}" //
                .formatted(json(inkStages), inkMillis, ink.usesCudaGraph(), divergence, agreement, ink.energy(), arrows);
        return pack(json, ink.picture, q);
    }

    private byte[] galaxyFrame(Map<String, String> q) throws Exception {
        if (q.containsKey("restart")) {
            galaxy.restart();
            mapMillis = 0;
        }
        if (galaxy.steps() < 1500) {
            long start = System.nanoTime();
            galaxy.step();
            // The first frames also compile the kernels; their time is not a frame time.
            mapMillis = galaxy.steps() > 10 ? smooth(mapMillis, (System.nanoTime() - start) / 1e6) : 0;
            mapStages = galaxy.stages();
        }
        StringBuilder names = new StringBuilder("[");
        for (int c = 0; c < Images.CLASSES.length; c++) {
            double[] m = galaxy.middle(c);
            names.append(c == 0 ? "" : ",").append("[%.0f,%.0f]".formatted(m[0], m[1]));
        }
        String json = "{\"stages\":%s,\"ms\":%.3f,\"step\":%d,\"loss\":%.4f,\"names\":%s]}".formatted(json(mapStages), mapMillis, galaxy.steps(), galaxy.loss(), names);
        return pack(json, galaxy.picture, q);
    }

    private static double smooth(double old, double now) {
        return old == 0 ? now : 0.95 * old + 0.05 * now;
    }

    /** JSON length, JSON, then the picture: RGBA pixels as they left the GPU, or JPEG for slow connections. */
    private static byte[] pack(String json, IntArray picture, Map<String, String> q) throws IOException {
        byte[] head = json.getBytes(StandardCharsets.UTF_8);
        int padded = (head.length + 7) / 4 * 4;
        if ("jpeg".equals(q.get("as"))) {
            BufferedImage image = new BufferedImage(Picture.W, Picture.H, BufferedImage.TYPE_INT_BGR);
            int[] pixels = ((java.awt.image.DataBufferInt) image.getRaster().getDataBuffer()).getData();
            MemorySegment.copy(picture.getSegment(), ValueLayout.JAVA_INT, 0, pixels, 0, pixels.length);
            ByteArrayOutputStream jpeg = new ByteArrayOutputStream(1 << 19);
            ImageIO.setUseCache(false);
            ImageIO.write(image, "jpeg", jpeg);
            return ByteBuffer.allocate(padded + jpeg.size()).order(java.nio.ByteOrder.LITTLE_ENDIAN).putInt(head.length).put(head).position(padded).put(jpeg.toByteArray()).array();
        }
        byte[] out = new byte[padded + 4 * Picture.W * Picture.H];
        ByteBuffer.wrap(out).order(java.nio.ByteOrder.LITTLE_ENDIAN).putInt(head.length).put(head);
        MemorySegment.copy(picture.getSegment(), ValueLayout.JAVA_BYTE, 0, out, padded, 4 * Picture.W * Picture.H);
        return out;
    }

    // ------------------------------------------------------------------------------------ questions

    private String about() {
        String cells = Cells.all().stream().map(c -> "{\"id\":\"%s\",\"name\":\"%s\",\"group\":\"%s\",\"what\":\"%s\"}".formatted(c.id(), c.name(), c.group(), c.what())).collect(Collectors.joining(","));
        String classes = java.util.stream.IntStream.range(0, 10).mapToObj(c -> "{\"name\":\"%s\",\"colour\":%s}".formatted(Images.CLASSES[c], java.util.Arrays.toString(Galaxy.colour(c)))).collect(Collectors.joining(","));
        String map = galaxy == null ? "null" : "{\"accuracy\":%.4f,\"variance\":%.3f,\"purity\":%.3f,\"edges\":%d,\"preparation\":%s}".formatted(galaxy.accuracy(), galaxy.captured(), galaxy.purity(), galaxy.edges(), json(galaxy.preparation));
        return "{\"device\":\"%s\",\"java\":\"%s\",\"width\":%d,\"height\":%d,\"ink\":%b,\"cells\":[%s],\"classes\":[%s],\"galaxy\":%s}".formatted(device, Runtime.version().feature(), Picture.W, Picture.H, ink != null, cells, classes, map);
    }

    private String similar(Map<String, String> q) throws Exception {
        int id = q.containsKey("id") ? Integer.parseInt(q.get("id")) : galaxy.at(number(q, "x"), number(q, "y"));
        int[] near = galaxy.similar(id);
        String others = java.util.Arrays.stream(near).mapToObj(i -> "{\"id\":%d,\"class\":%d,\"at\":%s}".formatted(i, images.labels()[i], place(i))).collect(Collectors.joining(","));
        return "{\"id\":%d,\"class\":%d,\"predicted\":%d,\"at\":%s,\"near\":[%s]}".formatted(id, images.labels()[id], galaxy.isTest(id) ? galaxy.predicted(id) : -1, place(id), others);
    }

    private String place(int i) {
        double[] at = galaxy.place(i);
        return "[%.0f,%.0f]".formatted(at[0], at[1]);
    }

    private byte[] thumbnail(int id) throws IOException {
        int c = images.labels()[id];
        int[] colour = Galaxy.colour(c);
        BufferedImage image = new BufferedImage(28, 28, BufferedImage.TYPE_INT_RGB);
        for (int i = 0; i < 784; i++) {
            int v = images.pixels()[id * 784 + i] & 255;
            image.setRGB(i % 28, i / 28, tint(v, colour[0]) << 16 | tint(v, colour[1]) << 8 | tint(v, colour[2]));
        }
        ByteArrayOutputStream png = new ByteArrayOutputStream();
        ImageIO.write(image, "png", png);
        return png.toByteArray();
    }

    /** Dark to the class colour to white. */
    private static int tint(int v, int c) {
        return v < 160 ? 12 + v * c / 200 : Math.min(255, 12 + 160 * c / 200 + (v - 160) * (243 - 160 * c / 200) / 95);
    }

    private String cell(String id) throws IOException {
        Cell cell = Cells.all().stream().filter(c -> c.id().equals(id)).findFirst().orElseThrow();
        Cell.Outcome o = cell.run();
        return "{\"id\":\"%s\",\"status\":\"%s\",\"micros\":%.1f,\"detail\":%s,\"source\":%s}".formatted(id, o.status(), o.micros(), quote(o.detail()), quote(Source.of(id, ROOT)));
    }

    // ------------------------------------------------------------------------------------ plumbing

    private static String json(Map<String, Double> stages) {
        return stages.entrySet().stream().map(e -> "\"%s\":%.1f".formatted(e.getKey().replaceFirst(".*\\.", ""), e.getValue())).collect(Collectors.joining(",", "{", "}"));
    }

    private static String quote(String s) {
        return '"' + s.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", "\\n").replace("\r", "").replace("\t", "    ").replaceAll("\\p{Cntrl}", "") + '"';
    }

    private static float number(Map<String, String> q, String key) {
        return Float.parseFloat(q.getOrDefault(key, "0"));
    }

    private static Map<String, String> query(HttpExchange exchange) {
        Map<String, String> out = new HashMap<>();
        String raw = exchange.getRequestURI().getRawQuery();
        for (String pair : raw == null ? List.<String>of() : List.of(raw.split("&"))) {
            int i = pair.indexOf('=');
            out.put(i < 0 ? pair : pair.substring(0, i), i < 0 ? "" : java.net.URLDecoder.decode(pair.substring(i + 1), StandardCharsets.UTF_8));
        }
        return out;
    }

    private static void file(HttpExchange exchange) throws IOException {
        String path = exchange.getRequestURI().getPath();
        Path web = ROOT.resolve("web").toRealPath(), file = web.resolve(path.equals("/") ? "index.html" : path.substring(1)).normalize();
        if (!file.startsWith(web) || !Files.isRegularFile(file)) {
            exchange.sendResponseHeaders(404, -1);
            return;
        }
        send(exchange, TYPES.getOrDefault(path.equals("/") ? "html" : path.replaceFirst(".*\\.", ""), "application/octet-stream"), Files.readAllBytes(file));
    }

    private static void sendUnsupported(HttpExchange exchange, String reason) throws IOException {
        byte[] body = ("{\"error\":" + quote(reason) + "}").getBytes(StandardCharsets.UTF_8);
        exchange.getResponseHeaders().set("Content-Type", "application/json");
        exchange.getResponseHeaders().set("Cache-Control", "no-store");
        exchange.sendResponseHeaders(501, body.length);
        exchange.getResponseBody().write(body);
    }

    private static void send(HttpExchange exchange, String type, byte[] body) throws IOException {
        exchange.getResponseHeaders().set("Content-Type", type);
        exchange.getResponseHeaders().set("Cache-Control", "no-store");
        exchange.sendResponseHeaders(200, body.length);
        exchange.getResponseBody().write(body);
    }
}
