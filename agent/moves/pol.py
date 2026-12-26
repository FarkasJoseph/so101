def pol(r, deg, z):
    "The place r mm from the base, deg to the arm's left and z mm over the desk, as (x, y, z)."
    import numpy as np
    return (r*np.cos(np.radians(deg)), r*np.sin(np.radians(deg)), z)
