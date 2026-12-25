def noughts(mine, yours, board="piece of paper", start=False):
    "Plays noughts and crosses against the person on a sheet of paper, and clears its own pieces away at the end. mine and yours: what the arm and the person put down, like \"red brick\" and \"coin\". start: whether the arm begins."
    LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
    sheet = max([outline(board, at=p) for p in find(board)], key=lambda o: o["long"], default=None) or outline(board)  # the largest one
    turn = np.radians(sheet["turn"])
    along, across = sheet["long"] / 3 * np.array([np.cos(turn), np.sin(turn)]), sheet["wide"] / 3 * np.array([-np.sin(turn), np.cos(turn)])
    middle = np.array(mm(pixel(sheet["x"], sheet["y"], sheet["high"])))  # paper is flat, however thick it looks
    cells = [middle + i * along + j * across for i in (-1, 0, 1) for j in (-1, 0, 1)]
    homes, known, waited = find(mine), {}, 0
    if not homes:
        raise RuntimeError(f"I can't see any {mine} within reach")

    def read():
        "What lies in each cell, and the pixels of the arm's pieces: {cell: pixel}, and those beside the board."
        in_cell, on, spare = [None] * 9, {}, []
        for name in (mine, yours):
            for p in find(name):
                far = [np.linalg.norm(mm(p, 6) - c) for c in cells]
                c = int(np.argmin(far))
                if far[c] < sheet["wide"] / 5:
                    in_cell[c] = name
                    on |= {c: p} if name == mine else {}
                elif name == mine:
                    spare.append(p)
        return tuple(in_cell), on, spare

    def won(b):
        return next((b[i] for i, j, k in LINES if b[i] and b[i] == b[j] == b[k]), None)

    def value(b, who):
        "How good that is for the arm (1, 0 or -1) if `who` is next, and the best cell for them."
        if won(b):
            return (1 if won(b) == mine else -1), None
        if (b, who) not in known:
            best = [(value(b[:c] + (who,) + b[c + 1:], yours if who == mine else mine)[0] * .9, c) for c in (4, 0, 2, 6, 8, 1, 3, 5, 7) if not b[c]]
            known[b, who] = (max if who == mine else min)(best, key=lambda v: v[0]) if best else (0, None)
        return known[b, who]

    def lay(p, to):
        "Moves its piece from one pixel to the other. Returns whether that worked: somebody may get in the way."
        try:
            move(mine, "at", tuple(int(v) for v in to), at=p)
            return True
        except Exception as no:
            print(no)
            job()  # puts down what it may still hold

    while waited < 150:
        b, on, spare = read()
        if won(b) or all(b):
            end = {mine: "I won", yours: "you won", None: "a draw"}[won(b)]
            break
        if b.count(yours) - b.count(mine) < (not start):
            changed(2)  # that doesn't see everything: a silver coin on white paper has the paper's colour. So it looks again anyway
            waited += 1
        elif spare:
            waited = 0 if any(lay(p, pixel(*cells[value(b, mine)[1]])) for p in spare) else waited + 30
        else:
            return print(f"I have no {mine} left")
    else:
        end = "I give up: nobody moves, or I can't"
    print(end)
    while any(lay(p, room(40, *mm(homes[0]))) for p in read()[1].values()):  # clears its own away, each time one that it can get at
        pass
    print(end)
