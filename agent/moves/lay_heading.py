def lay_heading(x, y, heading, x2, y2, heading2, name='domino', via=()):
    "Takes the flat domino near (x, y) mm and lays its middle at (x2, y2) mm. heading: about which way one of its ends points now, in deg, heading2: which way that same end is to point then. Turns it on the desk first if the wrist can't do it in one go."
    for go in range(3):
        t=look_closer(name,x,y)
        if np.hypot(t['x']-x,t['y']-y)>25: raise RuntimeError("no %s lies near x %.0f y %.0f" % (name,x,y))
        h=heading+((t['turn']-heading+90)%180-90)
        a1=np.degrees(np.arctan2(t['y'],t['x'])); a2=np.degrees(np.arctan2(y2,x2))
        roll=(h+90-a1+110)%180-110
        ways=[roll+a1+d-a2 for d in ((heading2-h+180)%360-180,(heading2-h+180)%360-540,(heading2-h+180)%360+180)]
        ok=[r for r in ways if -109<=r<=39]
        if ok and -109<=roll<=39: break
        d=(heading2-h+180)%360-180
        d=float(np.clip(d,-85,85)); print("turning it on the desk by %.0f deg" % d)
        swivel(t,d); x,y,heading=t['x'],t['y'],h+d
    else: raise RuntimeError("the wrist can't turn it that way")
    jaws(42); reach(t['x'],t['y'],70,roll=roll); feel(t['x'],t['y'],3,roll=roll)
    if jaws(0)<15: raise RuntimeError("the jaws missed it")
    reach(t['x'],t['y'],80,roll=roll)
    [reach(*v,80,roll=float(np.clip(roll,-109,39))) for v in via]; reach(x2,y2,80,roll=ok[0]); feel(x2,y2,3,roll=ok[0])
    jaws(36); reach(x2,y2,100,roll=ok[0])
    print("laid at x %.0f y %.0f" % (x2,y2))
