package stack;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** Cuts methods out of the source files, so that the page shows the code that runs and not a copy of it. */
final class Source {

    private static final Map<String, List<String>> METHODS = Map.ofEntries( //
            Map.entry("kc", List.of("blockSum")), Map.entry("mma", List.of("mmaGemm")), Map.entry("dp", List.of("triangle", "fillTriangleRow")), //
            Map.entry("tile", List.of("tileMatmul")), Map.entry("solverdx", List.of("cholesky")), Map.entry("blasdx", List.of("triangular")), //
            Map.entry("fftdx", List.of("convolve")), Map.entry("blas", List.of("blas")), Map.entry("blaslt", List.of("blasLt")), Map.entry("fft", List.of("fft")), //
            Map.entry("conv", List.of("conv")), Map.entry("sdpa", List.of("attention")), Map.entry("rand", List.of("rand")), Map.entry("sparse", List.of("sparse")), //
            Map.entry("cutlass", List.of("cutlass")), Map.entry("cudf", List.of("cudf")), Map.entry("cuvs", List.of("cuvs")), Map.entry("nccl", List.of("nccl")), //
            Map.entry("graph", List.of("step", "cudaGraph")), Map.entry("streams", List.of("busy", "streams")));

    private Source() {
    }

    static String of(String cell, Path root) throws IOException {
        String all = Files.readString(root.resolve("src/stack/Cells.java"));
        StringBuilder out = new StringBuilder();
        for (String method : METHODS.getOrDefault(cell, List.of())) {
            Matcher m = Pattern.compile("(?m)^(    /\\*\\*(?:(?!\\*/)[\\s\\S])*?\\*/\\n)?    static [\\w<>]+ " + method + "\\([^)]*\\)[^{;]*\\{").matcher(all);
            if (m.find()) {
                int end = all.indexOf("\n    }\n", m.end());
                out.append(all.substring(m.start(), end + 6).stripIndent()).append("\n\n");
            }
        }
        return out.toString().strip();
    }
}
