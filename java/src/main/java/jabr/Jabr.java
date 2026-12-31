package jabr;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.ArrayList;
import java.util.List;
import static java.lang.foreign.ValueLayout.*;

/** Library information for the Jabr Java wrapper. */
public final class Jabr {
    private Jabr() {}

    public static void load() { Native.call(Native.lib().VERSION); }

    public static String libraryPath() { return Native.lib().PATH; }

    public static int version() { return (Integer) Native.call(Native.lib().VERSION); }

    public static boolean hasType(String tag) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment s = arena.allocateFrom(tag);
            return Native.callInt(Native.lib().HAS_TYPE, s) != 0;
        }
    }

    public static List<String> availableTags() {
        List<String> out = new ArrayList<>();
        for (String t : Loader.ALL_TAGS) if (hasType(t)) out.add(t);
        return out;
    }

    public static long scalarSize(String tag) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment s = arena.allocateFrom(tag);
            long n = Native.callLong(Native.lib().SCALAR_SIZE, s);
            if (n == 0) throw new JabrException("unknown scalar type \"" + tag + "\"");
            return n;
        }
    }

    public static long scalarAlign(String tag) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment s = arena.allocateFrom(tag);
            long n = Native.callLong(Native.lib().SCALAR_ALIGN, s);
            if (n == 0) throw new JabrException("unknown scalar type \"" + tag + "\"");
            return n;
        }
    }
}
