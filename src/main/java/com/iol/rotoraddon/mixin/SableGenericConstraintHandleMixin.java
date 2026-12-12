package com.iol.rotoraddon.mixin;

import com.iol.rotoraddon.mixin.access.SableGenericConstraintHandleAccess;
import org.joml.Vector3d;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Invoker;

@Mixin(targets = "com.verr1.synaxis.foundation.physics.sable.SableGenericConstraintHandle", remap = false)
public interface SableGenericConstraintHandleMixin extends SableGenericConstraintHandleAccess {
    @Override
    @Invoker(value = "getJointImpulses", remap = false)
    void rotoraddon$getJointImpulses(Vector3d linearImpulse, Vector3d angularImpulse);
}
