package stack;

import java.util.function.BooleanSupplier;

/**
 * One cell of the stack map: a piece of the NVIDIA stack, a task that uses it, and a check of the result
 * against a reference computed on the host.
 */
public record Cell(String id, String name, String group, String what, BooleanSupplier installed, Proof proof) {

    /** Runs the task, throws if the result is wrong, and returns what to show. */
    @FunctionalInterface
    public interface Proof {
        Shown run() throws Exception;
    }

    /** GPU microseconds of the task itself, and one line about the check. */
    public record Shown(double micros, String checked) {
    }

    public enum Status {
        PASS, FAIL, MISSING
    }

    public record Outcome(Cell cell, Status status, double micros, String detail) {
    }

    public Outcome run() {
        try {
            if (!installed.getAsBoolean()) {
                return new Outcome(this, Status.MISSING, 0, "not installed");
            }
            Shown shown = proof.run();
            return new Outcome(this, Status.PASS, shown.micros(), shown.checked());
        } catch (Throwable t) {
            Throwable root = t;
            while (root.getCause() != null) {
                root = root.getCause();
            }
            if (Boolean.getBoolean("stack.trace")) {
                t.printStackTrace();
            }
            return new Outcome(this, Status.FAIL, 0, root.getClass().getSimpleName() + ": " + root.getMessage());
        }
    }

    /** The largest absolute difference must stay under the limit. */
    static String within(double worst, double limit, String against) {
        if (!(worst <= limit)) {
            throw new AssertionError("max error %.3g is over %.1g against %s".formatted(worst, limit, against));
        }
        return "max error %.1e vs %s".formatted(worst, against);
    }

    static String require(boolean condition, String statement) {
        if (!condition) {
            throw new AssertionError("not true: " + statement);
        }
        return statement;
    }
}
