package b5;

import utils.StreamWriter;

import java.util.Arrays;

/**
 * In-memory replacement for the DeXOR bundle's utils.StreamWriter (baselines/src/DeXOR @ 06128b3).
 *
 * The bundle's writer appends every 1 KiB of output to a file (a new FileOutputStream per KiB). This class keeps
 * the identical bit-packing code (MSB first, zero padding of the last byte, same (byte) cast) but writes into a
 * growable byte array, so timing excludes file I/O (PROTOCOL 4.3 Tier A: in-memory). The harness checks on every
 * rate run that the bytes produced here are identical to the bundle writer's file output (field "identical").
 */
public final class MemStreamWriter extends StreamWriter {
    private byte[] buf;
    private int pos = 0;
    private int currentByte = 0;
    private int leftBits = 8;
    private int deltaBits = 0;

    public MemStreamWriter(int capacity) {
        super("<memory>");  // the parent constructor only stores the name; no file is opened
        buf = new byte[Math.max(capacity, 64)];
    }

    private void put(int b) {
        if (pos == buf.length) buf = Arrays.copyOf(buf, buf.length * 2);
        buf[pos++] = (byte) b;
    }

    private void saveByte() {
        if (leftBits == 8) return;
        currentByte <<= leftBits; // padding with 0
        put(currentByte);
        leftBits = 8;
        currentByte = 0;
    }

    @Override
    public int track_bits() {
        int b = deltaBits;
        deltaBits = 0;
        return b;
    }

    @Override
    public void clear() {
        if (currentByte == 0 && leftBits == 8) return;
        saveByte();
    }

    @Override
    public void write(boolean b) {
        deltaBits += 1;
        leftBits--;
        currentByte = (currentByte << 1) | (b ? 1 : 0);
        if (leftBits == 0) saveByte();
    }

    @Override
    public void write(long value, int size) {
        deltaBits += Math.max(0, size);
        while (size > 0) {
            int len = Math.min(leftBits, size);
            int mask = (1 << len) - 1;
            currentByte <<= len;
            currentByte |= (byte) ((value >> (size - len)) & mask);
            leftBits -= len;
            if (leftBits == 0) saveByte();
            size -= len;
        }
    }

    @Override
    public void write(int value, int size) {
        write((long) value, size);
    }

    @Override
    public void write(float value, int size) {
        write((long) Float.floatToRawIntBits(value), size);
    }

    @Override
    public void write(double value, int size) {
        write(Double.doubleToRawLongBits(value), size);
    }

    public byte[] toByteArray() {
        return Arrays.copyOf(buf, pos);
    }
}
