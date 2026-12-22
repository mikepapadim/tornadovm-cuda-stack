package stack;

import java.util.List;
import java.util.Set;

/** Runs the cells and prints one line each. Exits with 1 if any cell fails. */
public class Check {

    public static void main(String[] args) {
        Set<String> only = Set.of(String.join(" ", args).toLowerCase().split("[ ,]+"));
        List<Cell> cells = Cells.all().stream().filter(c -> only.contains("") || only.contains(c.id())).toList();
        if (!only.contains("") && cells.size() < only.size()) {
            System.err.println("There is no test with that name. Choose from: " + String.join(" ", Cells.all().stream().map(Cell::id).toList()));
            System.exit(2);
        }
        int failed = 0, missing = 0;
        for (Cell cell : cells) {
            Cell.Outcome o = cell.run();
            String status = switch (o.status()) {
                case PASS -> "\033[1;32mPASS\033[0m";
                case FAIL -> "\033[1;31mFAIL\033[0m";
                case MISSING -> "\033[33m----\033[0m";
            };
            System.out.printf("%s  %-20s %10s  %s%n", status, cell.name(), o.micros() > 0 ? "%.1f us".formatted(o.micros()) : "", o.detail());
            failed += o.status() == Cell.Status.FAIL ? 1 : 0;
            missing += o.status() == Cell.Status.MISSING ? 1 : 0;
        }
        System.out.printf("%n%d passed, %d failed, %d not installed%n", cells.size() - failed - missing, failed, missing);
        System.exit(failed == 0 ? 0 : 1);
    }
}
