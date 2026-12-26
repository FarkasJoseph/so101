def into_cup(x, y, cup, along=0, name='domino', high=72, via=(), thing=None):
    "Takes the flat thing of that name near (x, y) mm across its narrow way, along mm from its middle toward the arm's right, and lets it go in the mouth of an open cup whose middle is at cup=(x, y) mm."
    t=thing or look_closer(name,x,y)
    if np.hypot(t['x']-x,t['y']-y)>25: raise RuntimeError("no %s lies near x %.0f y %.0f" % (name,x,y))
    a=np.radians(t['turn']); u=np.array([np.cos(a),np.sin(a)]); u=u if u[1]<0 else -u
    g=np.array([t['x'],t['y']])+along*u
    w=np.degrees(np.arctan2(g[1],g[0])); roll=float((t['turn']+90-w+110)%180-110)
    skew=roll>39; roll=39 if 39<roll<=55 else -109 if roll>55 or roll<-109 else roll
    if not -109<=roll<=39: raise RuntimeError("the wrist can't get across the %s" % name)
    jaws(46 if skew else 37); reach(g[0],g[1],80,roll=roll); feel(g[0],g[1],3 if name=='domino' else 5,roll=roll)
    if jaws(0)<14: raise RuntimeError("the jaws missed the %s" % name)
    reach(g[0],g[1],95 if np.hypot(*g)>300 else 110,roll=roll)
    cw=np.degrees(np.arctan2(cup[1],cup[0])); top=min(135,85+.31*np.hypot(*cup),108 if np.hypot(*cup)<150 else 135)
    [reach(*v) for v in via]; reach(cup[0],cup[1],top,roll=0); reach(cup[0],cup[1],high+12,roll=0)
    jaws(42); reach(cup[0],cup[1],top,roll=0)
