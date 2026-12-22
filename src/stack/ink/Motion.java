package stack.ink;

import static stack.ink.InkKernels.*;

/** The motion arrows for the page: position and motion of every patch with enough texture, in picture pixels. */
public final class Motion {

    private Motion() {
    }

    public static String arrows(Ink ink) {
        StringBuilder out = new StringBuilder("[");
        for (int i = 0; i < PATCHES; i++) {
            if (ink.trusted(i)) {
                int x = i % (MW / P) * P * 4 + 16, y = i / (MW / P) * P * 4 + 16;
                out.append(out.length() == 1 ? "" : ",").append(x).append(',').append(y) //
                        .append(',').append(Math.round(ink.flow.get(4 * i) * 400) / 100.0).append(',').append(Math.round(ink.flow.get(4 * i + 1) * 400) / 100.0);
            }
        }
        return out.append(']').toString();
    }
}
