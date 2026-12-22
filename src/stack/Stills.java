package stack;

import java.awt.image.BufferedImage;
import java.io.File;
import java.nio.file.Path;
import java.util.Arrays;

import javax.imageio.ImageIO;

import stack.galaxy.Galaxy;
import stack.galaxy.Images;
import stack.ink.Ink;
import stack.picture.Picture;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/** Runs a scene without a browser: stills in recordings/, stage times and checks on the terminal. */
public class Stills {

    public static void main(String[] args) throws Exception {
        boolean graph = args.length > 1 && args[1].equals("graph");
        new File("recordings").mkdirs();
        if (args[0].equals("ink")) {
            ink(graph);
        } else {
            galaxy(graph);
        }
    }

    private static void ink(boolean graph) throws Exception {
        try (Ink ink = new Ink(graph)) {
            double[] ms = new double[600];
            for (int f = 0; f < ms.length; f++) {
                long t = System.nanoTime();
                boolean words = f < 200;
                ink.step(new float[4], words ? 0.012f : 0, words ? 0.988f : 0.9985f, f < 20 ? 0 : 0.05f);
                ms[f] = (System.nanoTime() - t) / 1e6;
                if (f % 75 == 74) {
                    save(ink.picture, "ink-%03d".formatted(f + 1));
                    System.out.printf("frame %d: divergence %.2e, motion agreement %.3f%n", f + 1, ink.divergence(), ink.motionAgreement());
                }
            }
            report(ink.stages(), ms, graph);
        }
    }

    private static void galaxy(boolean graph) throws Exception {
        long start = System.nanoTime();
        try (Galaxy g = new Galaxy(Images.load(Path.of(System.getProperty("stack.root"), "work/data")), graph)) {
            System.out.printf("prepared in %.1f s: %s%n", (System.nanoTime() - start) / 1e9, g.preparation);
            System.out.printf("components keep %.3f of the variance, |BtB - I| %.1e, %d edges, attention accuracy %.4f, cluster purity %.3f%n", g.captured(), g.orthogonality(), g.edges(), g.accuracy(), g.purity());
            double[] ms = new double[500];
            for (int f = 0; f < ms.length; f++) {
                long t = System.nanoTime();
                g.step();
                ms[f] = (System.nanoTime() - t) / 1e6;
                if (f == 0 || f % 100 == 99) {
                    save(g.picture, "galaxy-%03d".formatted(f + 1));
                    System.out.printf("step %d: KL %.3f%n", g.steps(), g.loss());
                }
            }
            System.out.printf("nearest on the map has the same class: %.3f%n", g.mapAgreement());
            report(g.stages(), ms, graph);
        }
    }

    private static void report(Object stages, double[] ms, boolean graph) {
        double[] steady = Arrays.copyOfRange(ms, 50, ms.length);
        Arrays.sort(steady);
        System.out.printf("%s%nCUDA graph %s: median %.2f ms per frame%n", stages, graph, steady[steady.length / 2]);
    }

    static void save(IntArray picture, String name) throws Exception {
        BufferedImage image = new BufferedImage(Picture.W, Picture.H, BufferedImage.TYPE_INT_RGB);
        for (int i = 0; i < Picture.W * Picture.H; i++) {
            int p = picture.get(i);
            image.setRGB(i % Picture.W, i / Picture.W, (p & 255) << 16 | p & 0xff00 | p >> 16 & 255);
        }
        ImageIO.write(image, "png", new File("recordings/" + name + ".png"));
    }
}
