package stack.galaxy;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.zip.GZIPInputStream;

/** Fashion-MNIST: 70,000 pictures of clothes, 28 x 28 pixels, the 10,000 test images last. */
public record Images(byte[] pixels, byte[] labels) {

    public static final String[] CLASSES = { "T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot" };

    public static Images load(Path folder) throws IOException {
        byte[] pixels = new byte[GalaxyKernels.N * GalaxyKernels.PIXELS], labels = new byte[GalaxyKernels.N];
        read(folder.resolve("train-images-idx3-ubyte.gz"), 16, pixels, 0, GalaxyKernels.TRAIN * GalaxyKernels.PIXELS);
        read(folder.resolve("t10k-images-idx3-ubyte.gz"), 16, pixels, GalaxyKernels.TRAIN * GalaxyKernels.PIXELS, GalaxyKernels.TEST * GalaxyKernels.PIXELS);
        read(folder.resolve("train-labels-idx1-ubyte.gz"), 8, labels, 0, GalaxyKernels.TRAIN);
        read(folder.resolve("t10k-labels-idx1-ubyte.gz"), 8, labels, GalaxyKernels.TRAIN, GalaxyKernels.TEST);
        return new Images(pixels, labels);
    }

    private static void read(Path file, int header, byte[] into, int at, int length) throws IOException {
        try (var in = new DataInputStream(new BufferedInputStream(new GZIPInputStream(Files.newInputStream(file)), 1 << 16))) {
            in.skipNBytes(header);
            in.readFully(into, at, length);
        }
    }
}
