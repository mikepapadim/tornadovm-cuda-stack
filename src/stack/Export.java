package stack;

import java.awt.image.BufferedImage;
import java.io.File;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

import javax.imageio.ImageIO;

import stack.galaxy.Galaxy;
import stack.galaxy.Images;

/**
 * Computes the map of images and saves it for the web site, where it can be explored without a GPU. Writes
 * docs/map/points.bin (labels, predictions, then the positions at each key step) and the 10,000 test images as one picture.
 */
public class Export {

    private static final int[] STEPS = { 2, 20, 40, 70, 110, 170, 250, 262, 276, 296, 326, 370, 440, 560, 760, 1000, 1500 };
    private static final int N = 70_000, TEST = 10_000, FIRST = N - TEST;

    public static void main(String[] args) throws Exception {
        Path root = Path.of(System.getProperty("stack.root")), out = Files.createDirectories(root.resolve("docs/map"));
        Images images = Images.load(root.resolve("work/data"));
        ByteBuffer data = ByteBuffer.allocate(N + TEST + STEPS.length * N * 4).order(ByteOrder.LITTLE_ENDIAN);
        String accuracy, losses = "";
        try (Galaxy galaxy = new Galaxy(images, false)) {
            data.put(images.labels());
            for (int i = 0; i < TEST; i++) {
                data.put((byte) galaxy.predicted(FIRST + i));
            }
            for (int step : STEPS) {
                while (galaxy.steps() < step) {
                    galaxy.step();
                }
                losses += (losses.isEmpty() ? "" : ",") + "%.3f".formatted(galaxy.loss());
                positions(galaxy, data);
            }
            accuracy = "%.4f".formatted(galaxy.accuracy());
        }
        Files.write(out.resolve("points.bin"), data.array());
        String classes = IntStream.range(0, 10).mapToObj(c -> "{\"name\":\"%s\",\"colour\":%s}".formatted(Images.CLASSES[c], Arrays.toString(Galaxy.colour(c)))).collect(Collectors.joining(","));
        Files.writeString(out.resolve("map.json"), "{\"points\":%d,\"test\":%d,\"steps\":%s,\"loss\":[%s],\"accuracy\":%s,\"classes\":[%s]}%n".formatted(N, TEST, Arrays.toString(STEPS), losses, accuracy, classes));

        BufferedImage sheet = new BufferedImage(100 * 28, 100 * 28, BufferedImage.TYPE_BYTE_GRAY);
        for (int i = 0; i < TEST; i++) {
            for (int p = 0; p < 784; p++) {
                sheet.getRaster().setSample(i % 100 * 28 + p % 28, i / 100 * 28 + p / 28, 0, images.pixels()[(FIRST + i) * 784 + p] & 255);
            }
        }
        ImageIO.write(sheet, "jpeg", new File(out.toFile(), "images.jpg"));
        System.out.println("Written to " + out);
    }

    /** Centred and scaled so that nearly all points are within -1 to 1, as 16-bit numbers for -2 to 2. */
    private static void positions(Galaxy galaxy, ByteBuffer data) {
        double[] x = new double[N], y = new double[N];
        for (int i = 0; i < N; i++) {
            float[] at = galaxy.position(i);
            x[i] = at[0];
            y[i] = at[1];
        }
        double[] sx = x.clone(), sy = y.clone();
        Arrays.sort(sx);
        Arrays.sort(sy);
        int a = N / 500, b = N - 1 - a;
        double cx = (sx[a] + sx[b]) / 2, cy = (sy[a] + sy[b]) / 2, r = Math.max(sx[b] - sx[a], sy[b] - sy[a]) / 2;
        for (int i = 0; i < N; i++) {
            data.putShort((short) Math.round(Math.clamp((x[i] - cx) / r, -2, 2) * 16383));
            data.putShort((short) Math.round(Math.clamp((y[i] - cy) / r, -2, 2) * 16383));
        }
    }
}
