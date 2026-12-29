def until(which, step, tries=3):
    "The same for one thing after the other, until none is left. which: a function that gives the numbers still to do, by the list as it is then, the one to take first in front, like lambda: those('domino'). step: a function that does one, by its number, like lambda n: (hold(n), into(1)). If the jaws still hold something as it begins, it lays that down in a free place first. If one is refused, it clears away what is in the way, or takes another one first, and looks. It ends with an error if so many steps in a row bring nothing, or if the jaws hold something that somebody has to look at."
    from hands import Left
    if hands.holding():  # left over from a move that was broken off: no step could take anything, and which() doesn't list it
        known = bool(desk.held)  # broken off just as the jaws closed, the list doesn't know yet that they hold it
        def room(x, y):  # how far it is from there to the nearest thing
            return min([np.hypot(t["x"] - x, t["y"] - y) - max(t["long"] or 25, t["wide"] or 25) / 2 for t in desk.things.values()], default=999)
        spots = [(*pol(r, b, 0)[:2], b) for b in (0, 15, -15, 30, -25, 45, 60) for r in (230, 250, 210, 190)]
        x, y, b = max(spots, key=lambda s: min(room(s[0], s[1]), 60))  # the first one with room enough, else the one with most
        print("until: the jaws still hold something, so that is laid down first")
        lay(x, y, turn=b + 90)
        if not known:  # then lay() can't list it either, and its old place may still be on the list
            see()
    place = lambda n: np.array([desk.things[n]["x"], desk.things[n]["y"]])
    there = lambda n, places: max((i for i, p in enumerate(places, 1) if np.hypot(*(place(n) - p)) < 15), default=0)  # which of them that is, or 0. A look may give it another number
    least, idle, first, last, stuck, more, never = len(which()), 0, [], [], set(), 0, []
    while now := [n for n in which() if not there(n, never)]:
        if hands.enough:  # something else is wanted by now
            raise Left
        n = min(now, key=lambda n: (there(n, last) > 0, -there(n, first)))  # what was in the way last goes first
        at, helped = place(n), False
        try:
            step(n)
        except Exception as no:
            if hands.holding():
                raise
            print(f"until: {no}")
            if n in desk.things and not -hands.kin.hi[0] < bearing(*place(n)) < -hands.kin.lo[0]:  # that won't change by what the others do
                print(f"until: number {n} lies further round than the base turns, so it is left out")
                never.append(place(n))
                continue
            by, helps = getattr(no, "by", None), getattr(no, "helps", None)
            if helped := by in which() and by not in {n, *stuck}:  # else they are in each other's way
                first.append(place(by))
                stuck.add(n)
            else:
                try:
                    aside(by) if by else helps() if helps else see(*at)
                    helped = bool(by or helps)
                except Exception as also:
                    print(f"until: {also}")
                    see(*at)
                if n not in desk.things:  # it has gone further than that shows
                    see()
            if not helped:
                last.append(at)
        left = len([n for n in which() if not there(n, never)])
        if left > len(now) and more < tries:  # some have come to light from under others, or have fallen over. That isn't its fault, but not for ever
            least, more = left + 1, more + 1
        if left < least:
            least, idle, first, last, stuck = left, 0, [], [], set()
        else:
            idle += .5 if helped else 1  # what helps may take a step of its own
        print(f"until: {left} still to do")
        if idle >= tries:
            raise RuntimeError(f"until: the last steps have brought nothing, and {left} are still to do")
