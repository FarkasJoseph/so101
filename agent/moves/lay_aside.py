def lay_aside(thing, others=(), x=220, y=0):
    "Takes a flat thing that is in the way and lays it on the free place nearest to (x, y) mm. thing: what outlines(name, wrist=True) says of it, or of what lies beside something. others: the same of what lies near."
    held = lift_flat(thing, others)
    x, y = mm(room(70, x, y))
    reach(x, y, 70)
    feel(x, y, 5)
    jaws(min(held + 12, 66))
    reach(x, y, 90)
