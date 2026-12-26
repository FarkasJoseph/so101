def slide_cup(c, path, high=72, wide=90):
    "Slides an open cup whose middle is at c mm over the desk along path, a list of (x, y) mm for its middle, held by the left side of its rim, one finger inside."
    c=np.array(c,float); deg=np.degrees(np.arctan2(c[1],c[0])); n=np.radians(deg+101)
    o=(wide/2-3)*np.array([np.cos(n),np.sin(n)]); p=c+o
    ro=lambda q: float((np.degrees(n)-np.degrees(np.arctan2(q[1],q[0]))+109)%180-109)
    jaws(35); reach(p[0],p[1],high+40,roll=ro(p))
    if feel(p[0],p[1],high-18,roll=ro(p))>8:
        reach(p[0],p[1],high+40,roll=ro(p)); raise RuntimeError("a finger came down on the cup's rim")
    snap()
    print("the jaws closed to",jaws(0,gently=True),"mm on the rim")
    q=p
    for v in path:
        e=np.array(v,float)+o
        stroke([(*q,high-18),(*e,high-18)],roll=ro(p),speed=40); q=e
    jaws(35); reach(q[0],q[1],high+40,roll=ro(p))
