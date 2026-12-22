///usr/bin/env jbang "$0" "$@" ; exit $?
//JAVA 17+

import java.io.IOException;
import java.io.InputStream;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.URI;
import java.net.URLEncoder;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.stream.Collectors;

/**
 * Runs the demo without a clone: jbang ink@mikepapadim/tornadovm-cuda-stack. It keeps the sources and all downloads in one
 * folder, runs the same setup.sh and demo.sh as the repository, and opens the scene in the browser.
 */
public class CudaStack {

    private static final String ARCHIVE = "https://codeload.github.com/mikepapadim/tornadovm-cuda-stack/tar.gz/refs/heads/"
            + System.getenv().getOrDefault("CUDA_STACK_BRANCH", "main");
    private static final HttpClient HTTP = HttpClient.newBuilder().followRedirects(HttpClient.Redirect.NORMAL).connectTimeout(Duration.ofSeconds(10)).build();

    public static void main(String[] args) throws Exception {
        String scene = args.length == 0 ? "ink" : args[0];
        List<String> words = new ArrayList<>(Arrays.asList(args).subList(Math.min(1, args.length), args.length));
        if (!List.of("ink", "images", "stack", "check").contains(scene)) {
            System.err.println("Choose one of: ink [your words], images, stack, check");
            System.exit(2);
        }
        Path home = home();
        update(home);
        // The fluid does not need cuDF, cuVS and NCCL.
        List<String> setup = new ArrayList<>(List.of("./setup.sh", "--quiet"));
        if (scene.equals("ink")) {
            setup.add("--ink");
        }
        int code = run(home, setup).waitFor();
        if (code != 0) {
            System.exit(code);
        }
        if (scene.equals("check")) {
            System.exit(run(home, List.of("./check.sh")).waitFor());
        }

        int port = freePort();
        String query = switch (scene) {
            case "ink" -> "scene=ink" + (words.isEmpty() ? "" : "&words=" + URLEncoder.encode(String.join(" ", words), StandardCharsets.UTF_8));
            case "images" -> "scene=galaxy";
            default -> "scene=map";
        };
        String url = "http://localhost:" + port + "/?" + query;
        Process demo = run(home, List.of("./demo.sh", "" + port));
        while (demo.isAlive() && !answers(port)) {
            Thread.sleep(300);
        }
        if (demo.isAlive()) {
            open(url, port);
        }
        System.exit(demo.waitFor());
    }

    private static Path home() {
        String own = System.getenv("CUDA_STACK_HOME"), cache = System.getenv("XDG_CACHE_HOME"), user = System.getenv("HOME");
        if (own != null && !own.isBlank()) {
            return Path.of(own).toAbsolutePath();
        }
        return (cache != null ? Path.of(cache) : Path.of(user != null ? user : System.getProperty("user.home"), ".cache")).resolve("tornadovm-cuda-stack");
    }

    /** Gets the sources, or a newer version of them. Without a network, an earlier download is used. */
    private static void update(Path home) throws Exception {
        Path tag = home.resolve(".version");
        boolean have = Files.exists(tag);
        try {
            HttpRequest.Builder request = HttpRequest.newBuilder(URI.create(ARCHIVE)).timeout(Duration.ofSeconds(60));
            if (have) {
                request.header("If-None-Match", Files.readString(tag));
            }
            HttpResponse<InputStream> response = HTTP.send(request.build(), HttpResponse.BodyHandlers.ofInputStream());
            try (InputStream body = response.body()) {
                if (response.statusCode() == 304) {
                    return;
                }
                if (response.statusCode() != 200) {
                    throw new IOException("GitHub answered " + response.statusCode());
                }
                Path next = Files.createDirectories(home).resolve(".next");
                delete(next);
                Files.createDirectories(next);
                Process tar = new ProcessBuilder("tar", "xz", "--strip-components=1", "-C", next.toString()).redirectError(ProcessBuilder.Redirect.INHERIT).start();
                try (var in = tar.getOutputStream()) {
                    body.transferTo(in);
                }
                if (tar.waitFor() != 0) {
                    throw new IOException("the archive is not complete");
                }
                // Only what came from the archive is replaced; the downloads in work/ stay.
                try (var files = Files.list(next)) {
                    for (Path file : files.collect(Collectors.toList())) {
                        Path to = home.resolve(file.getFileName());
                        delete(to);
                        Files.move(file, to);
                    }
                }
                delete(next);
                delete(home.resolve("build"));
                Files.writeString(tag, response.headers().firstValue("etag").orElse("none"));
            }
        } catch (IOException e) {
            if (!have) {
                System.err.println("Could not download the demo: " + e.getMessage());
                System.exit(1);
            }
            System.err.println("No update (" + e.getMessage() + "), using the version from before.");
        }
    }

    private static void delete(Path path) throws IOException {
        if (Files.isDirectory(path, java.nio.file.LinkOption.NOFOLLOW_LINKS)) {
            try (var files = Files.list(path)) {
                for (Path file : files.collect(Collectors.toList())) {
                    delete(file);
                }
            }
        }
        Files.deleteIfExists(path);
    }

    private static Process run(Path home, List<String> command) throws IOException {
        ProcessBuilder builder = new ProcessBuilder(command).directory(home.toFile()).inheritIO();
        builder.environment().put("CUDA_STACK_LAUNCHER", "1"); // this program prints the address itself
        Process process = builder.start();
        Runtime.getRuntime().addShutdownHook(new Thread(() -> {
            process.descendants().forEach(ProcessHandle::destroy);
            process.destroy();
        }));
        return process;
    }

    private static int freePort() throws IOException {
        for (int port = 8080; port < 8100; port++) {
            try (ServerSocket s = new ServerSocket(port, 1, InetAddress.getLoopbackAddress())) {
                return port;
            } catch (IOException taken) {
                // the next one
            }
        }
        throw new IOException("ports 8080 to 8099 are all taken");
    }

    private static boolean answers(int port) throws InterruptedException {
        try {
            return HTTP.send(HttpRequest.newBuilder(URI.create("http://localhost:" + port + "/about")).timeout(Duration.ofSeconds(5)).build(), HttpResponse.BodyHandlers.discarding()).statusCode() == 200;
        } catch (IOException e) {
            return false;
        }
    }

    private static void open(String url, int port) {
        boolean screen = System.getenv("DISPLAY") != null || System.getenv("WAYLAND_DISPLAY") != null;
        System.out.println("\n  " + url + "\n  Stop with Ctrl+C\n");
        if (System.getenv("SSH_CONNECTION") != null) {
            System.out.println("  On your own machine: ssh -L " + port + ":localhost:" + port + " " + System.getProperty("user.name") + "@<this machine>\n  then open " + url + "&jpeg=1\n");
        } else if ((screen || System.getProperty("os.name", "").toLowerCase().contains("mac")) && System.getenv("CUDA_STACK_NO_BROWSER") == null) {
            try {
                String opener = System.getProperty("os.name", "").toLowerCase().contains("mac") ? "open" : "xdg-open";
                new ProcessBuilder(opener, url).redirectErrorStream(true).redirectOutput(ProcessBuilder.Redirect.DISCARD).start();
            } catch (IOException e) {
                // The address is printed above.
            }
        }
    }
}
