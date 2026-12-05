package b5;

import utils.StreamReader;

/**
 * In-memory replacement for the DeXOR bundle's utils.StreamReader (baselines/src/DeXOR @ 06128b3).
 *
 * The bundle's reader re-opens the input file and skips to the current offset for every 1 KiB it consumes. This
 * class reads the same MSB-first bit layout from a byte array (bits past the end read as 0), so decode timing
 * excludes file I/O. The rate path decodes with the bundle's own reader; the decode mode also decodes with this
 * reader and reports whether both give the same words (field "mem_identical").
 */
public final class MemStreamReader extends StreamReader {
    private byte[] a;
    private int pointer = 0;
    private int leftBits = 8;

    /** @param existingFile any existing file: the parent constructor opens it and reads up to 1 KiB, unused. */
    public MemStreamReader(String existingFile, byte[] data) {
        super(existingFile);
        this.a = data;
        this.pointer = 0;
        this.leftBits = 8;
    }

    private int at(int i) {
        return i < a.length ? a[i] : 0;
    }

    @Override
    public void init() {  // called by the parent constructor before this object's fields are assigned
        leftBits = 8;
        pointer = 0;
    }

    @Override
    public long readLong(int size) {
        long res = 0;
        while (size >= leftBits) {
            int mask = (1 << leftBits) - 1;
            res = (res << leftBits) | (at(pointer) & mask);
            size -= leftBits;
            pointer++;
            leftBits = 8;
        }
        if (size > 0) {
            leftBits -= size;
            int mask = (1 << size) - 1;
            res = (res << size) | ((at(pointer) >> leftBits) & mask);
        }
        return res;
    }

    @Override
    public int readInt(int size) {
        return (int) readLong(size);
    }

    @Override
    public float readFloat(int size) {  // same expression as the bundle (unused by the double codecs)
        return Float.floatToIntBits((int) readLong(size));
    }

    @Override
    public double readDouble(int size) {
        return Double.longBitsToDouble(readLong(size));
    }

    @Override
    public boolean readBoolean() {
        return readLong(1) > 0;
    }
}
