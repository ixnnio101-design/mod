package com.iol.rotoraddon.mixin.access;

import org.joml.Vector3d;

/** Reads the latest solver impulse from Synaxis' Sable generic-joint wrapper. */
public interface SableGenericConstraintHandleAccess {
    void rotoraddon$getJointImpulses(Vector3d linearImpulse, Vector3d angularImpulse);
}
