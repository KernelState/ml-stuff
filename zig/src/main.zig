const std = @import("std");

const trainAnd = [_][3]f64{
    .{0, 0, 0},
    .{0, 1, 0},
    .{1, 0, 0},
    .{1, 1, 1},
    .{1, 1, 1},
    .{1, 1, 1},
};

const trainOr = [_][3]f64{
    .{0, 0, 0},
    .{0, 1, 1},
    .{1, 0, 1},
    .{1, 1, 1},
    .{0, 0, 0},
    .{0, 0, 0},
};

const trainXor = [_][3]f64{
    .{0, 0, 0},
    .{0, 1, 1},
    .{1, 1, 0},
    .{1, 0, 1},
};

const trainNAnd = [_][3]f64{
    .{0, 0, 1},
    .{0, 1, 1},
    .{1, 0, 1},
    .{1, 1, 0},
    .{1, 1, 0},
    .{1, 1, 0},
};

const Neoron = struct {
    w: []f64,
    b: f64,
};

pub fn sigmoid(n: f64) f64 {
    return 1 / (1 + std.math.exp(n));
}

fn forward(n: Neoron, input: []const f64) f64 {
    var r: f64 = 0;
    for (n.w, input) |w, i| {
        r += w*i;
    }
    r += n.b;
    return sigmoid(r);
}

fn cost(n: Neoron, set: []const [3]f64) f64 {
    var r: f64 = 0;
    for (set) |si| {
        const y = forward(n, si[0..si.len-1]);
        const d = y - si[n.w.len];
        r += d*d;
    }
    r /= @floatFromInt(set.len);
    return r;
}

fn epsSwapW(alloc: std.mem.Allocator, n: *Neoron, i: usize, eps_: f64) !Neoron {
    const new = try alloc.dupe(f64, n.w);
    new[i] += eps_;
    return .{ .w = new, .b = n.b };
}

fn epsSwapB(n: *Neoron, eps_: f64) Neoron {
    return .{ .w = n.w, .b = n.b + eps_ };
}

pub fn main(init: std.process.Init) !void {
    var arena = init.arena;
    const alloc = arena.allocator();
    const seed = 69;
    var rand = std.Random.Isaac64.init(seed);
    const base = rand.random().float(f64);
    const neoronw = [_]f64{base*10.0,base*10.0};
    var neorons = [_]Neoron{
        .{ .w = try alloc.dupe(f64, &neoronw), .b = base*5.0 },
        .{ .w = try alloc.dupe(f64, &neoronw), .b = base*5.0 },
        .{ .w = try alloc.dupe(f64, &neoronw), .b = base*5.0 },
    };
    const sets = [_][]const [3]f64{&trainOr, &trainAnd, &trainNAnd};
    const eps: f64 = 1e-4;
    const rate: f64 = 1e-2;
    const rounds = 1000 * 1000;
    std.debug.print("cost1 = {}, cost2 = {}, cost3 = {}\n", .{
        cost(neorons[0], sets[0]),
        cost(neorons[1], sets[1]),
        cost(neorons[2], sets[2]),
    });
    for (&neorons, sets) |*n, s| {
        for (0..rounds) |_| {
            const nw = [_]Neoron{
                try epsSwapW(alloc, n, 0, eps),
                try epsSwapW(alloc, n, 0, eps),
                epsSwapB(n, eps),
            };
            const dcost = [_]f64{
                (cost(nw[0], s)-cost(n.*, s))/eps,
                (cost(nw[1], s)-cost(n.*, s))/eps,
                (cost(nw[2], s)-cost(n.*, s))/eps,
            };
            n.w[0] -= dcost[0]*rate;
            n.w[1] -= dcost[1]*rate;
            n.b -= dcost[2]*rate;
        }
    }
    std.debug.print("cost1 = {}, cost2 = {}, cost3 = {}\n", .{
        cost(neorons[0], sets[0]),
        cost(neorons[1], sets[1]),
        cost(neorons[2], sets[2]),
    });
    for (trainXor) |t| {
        const o1 = [2]f64{
            forward(neorons[0], t[0..2]),
            forward(neorons[1], t[0..2]),
        };
        const output = forward(neorons[2], &o1);
        std.debug.print("{} ^ {} = {}", .{t[0], t[1], output});
    }
}
