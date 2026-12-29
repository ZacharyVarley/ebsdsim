//! Progress events from long operations (a simulation): one JSON object per event.
//!   {"kind":"log","text":…}
//!   {"kind":"progress","stage":…,"done":…,"total":…}
//! In the browser each event goes straight to the page (import env.es_event) so the UI can update
//! while the module is suspended on the GPU. Natively events queue until
//! es_events drains them.
const std = @import("std");
const builtin = @import("builtin");

const is_web = builtin.cpu.arch == .wasm32;
extern "env" fn es_event(ptr: [*]const u8, len: usize) void;

/// Natively the queue is shared with the thread that drains it (Python polls es_events while
/// a simulation runs on another thread): `busy` guards it.
pub const Sink = struct {
    gpa: std.mem.Allocator,
    queued: std.ArrayList(u8) = .empty,
    scratch: std.ArrayList(u8) = .empty,
    busy: std.atomic.Value(bool) = .init(false),

    fn lock(self: *Sink) void {
        while (self.busy.cmpxchgWeak(false, true, .acquire, .monotonic) != null) std.atomic.spinLoopHint();
    }

    fn unlock(self: *Sink) void {
        self.busy.store(false, .release);
    }

    pub fn deinit(self: *Sink) void {
        self.queued.deinit(self.gpa);
        self.scratch.deinit(self.gpa);
    }

    fn send(self: *Sink, line: []const u8) void {
        if (is_web) {
            es_event(line.ptr, line.len);
        } else {
            self.lock();
            defer self.unlock();
            self.queued.ensureUnusedCapacity(self.gpa, line.len + 1) catch return;
            self.queued.appendSliceAssumeCapacity(line);
            self.queued.appendAssumeCapacity('\n');
        }
    }

    /// Queued events (native), newline separated; `take` copies up to buf.len bytes of whole
    /// lines and removes them. Returns the bytes copied.
    pub fn take(self: *Sink, buf: []u8) usize {
        self.lock();
        defer self.unlock();
        var end: usize = 0;
        var i: usize = 0;
        while (i < self.queued.items.len) : (i += 1) {
            if (self.queued.items[i] == '\n') {
                if (i + 1 > buf.len) break;
                end = i + 1;
            }
        }
        @memcpy(buf[0..end], self.queued.items[0..end]);
        self.queued.replaceRangeAssumeCapacity(0, end, &.{});
        return end;
    }

    pub fn pending(self: *Sink) usize {
        self.lock();
        defer self.unlock();
        return self.queued.items.len;
    }

    pub fn log(self: *Sink, comptime fmt: []const u8, args: anytype) void {
        var text: [768]u8 = undefined;
        const t = std.fmt.bufPrint(&text, fmt, args) catch text[0..];
        self.scratch.clearRetainingCapacity();
        var w: std.Io.Writer.Allocating = .fromArrayList(self.gpa, &self.scratch);
        std.json.Stringify.value(.{ .kind = "log", .text = t }, .{}, &w.writer) catch return;
        self.scratch = w.toArrayList();
        self.send(self.scratch.items);
    }

    /// Any event: a struct with a `kind` field, as JSON.
    pub fn emit(self: *Sink, value: anytype) void {
        self.scratch.clearRetainingCapacity();
        var w: std.Io.Writer.Allocating = .fromArrayList(self.gpa, &self.scratch);
        std.json.Stringify.value(value, .{}, &w.writer) catch return;
        self.scratch = w.toArrayList();
        self.send(self.scratch.items);
    }
};
