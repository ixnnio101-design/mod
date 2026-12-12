package com.iol.rotoraddon.mixin.access;

import com.verr1.synaxis.foundation.physics.constraint.graph.ConstraintRuntime;

/** Access to Synaxis' live Sable-backed constraint runtime. */
public interface SableConstraintAccessAccess {
    ConstraintRuntime rotoraddon$getMirror();
}
