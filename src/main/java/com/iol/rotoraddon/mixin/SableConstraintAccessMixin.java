package com.iol.rotoraddon.mixin;

import com.iol.rotoraddon.mixin.access.SableConstraintAccessAccess;
import com.verr1.synaxis.foundation.physics.constraint.graph.ConstraintRuntime;
import com.verr1.synaxis.foundation.physics.sable.SableConstraintAccess;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

@Mixin(value = SableConstraintAccess.class, remap = false)
public interface SableConstraintAccessMixin extends SableConstraintAccessAccess {
    @Override
    @Accessor(value = "mirror", remap = false)
    ConstraintRuntime rotoraddon$getMirror();
}
