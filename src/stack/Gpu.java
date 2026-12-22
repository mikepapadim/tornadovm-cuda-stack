package stack;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.TornadoExecutionResult;
import uk.ac.manchester.tornado.api.WorkerGrid1D;
import uk.ac.manchester.tornado.api.WorkerGrid2D;
import uk.ac.manchester.tornado.api.enums.ProfilerMode;

/** Small helpers shared by the scenes and the cells: launch sizes, and GPU time per task. */
public final class Gpu {

    private static final Pattern TASK = Pattern.compile("\"([\\w.]+)\"\\s*:\\s*\\{[^{}]*?\"TASK_KERNEL_TIME\"\\s*:\\s*\"(\\d+)\"");

    private Gpu() {
    }

    /** Threads and threads per block, for a KernelContext kernel. */
    public static WorkerGrid1D threads(int global, int local) {
        WorkerGrid1D grid = new WorkerGrid1D((global + local - 1) / local * local);
        grid.setLocalWork(local, 1, 1);
        return grid;
    }

    public static WorkerGrid2D threads(int globalX, int globalY, int localX, int localY) {
        WorkerGrid2D grid = new WorkerGrid2D((globalX + localX - 1) / localX * localX, (globalY + localY - 1) / localY * localY);
        grid.setLocalWork(localX, localY, 1);
        return grid;
    }

    /** Tile blocks, for a TileContext kernel: nothing here counts threads. */
    public static WorkerGrid1D blocks(int x) {
        WorkerGrid1D grid = new WorkerGrid1D(x);
        grid.setLocalWork(1, 1, 1);
        return grid;
    }

    public static WorkerGrid2D blocks(int x, int y) {
        WorkerGrid2D grid = new WorkerGrid2D(x, y);
        grid.setLocalWork(1, 1, 1);
        return grid;
    }

    /** Runs the graph {@code runs} times and returns the GPU microseconds of each task in the last run. */
    public static Map<String, Double> run(TaskGraph graph, GridScheduler grid, int runs) throws Exception {
        try (TornadoExecutionPlan plan = new TornadoExecutionPlan(graph.snapshot())) {
            if (grid != null) {
                plan.withGridScheduler(grid);
            }
            plan.withProfiler(ProfilerMode.SILENT);
            TornadoExecutionResult result = null;
            for (int i = 0; i < runs; i++) {
                result = plan.execute();
            }
            return taskMicros(result);
        }
    }

    /** GPU time per task, from TornadoVM's profiler. The log may hold several executions: the last one wins. */
    public static Map<String, Double> taskMicros(TornadoExecutionResult result) {
        Map<String, Double> micros = new LinkedHashMap<>();
        Matcher m = TASK.matcher(result.getProfilerResult().getProfileLog());
        while (m.find()) {
            micros.put(m.group(1), Long.parseLong(m.group(2)) / 1e3);
        }
        return micros;
    }
}
