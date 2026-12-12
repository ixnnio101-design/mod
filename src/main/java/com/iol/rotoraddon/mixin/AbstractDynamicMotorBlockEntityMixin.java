package com.iol.rotoraddon.mixin;

import com.iol.rotoraddon.RotorIsolationAccess;
import com.iol.rotoraddon.RotorIsolationRuntime;
import com.iol.rotoraddon.RotorIsolationState;
import com.verr1.synaxis.content.blocks.motor.AbstractDynamicMotorBlockEntity;
import com.verr1.synaxis.content.blocks.motor.DynamicRevoluteMotorBlockEntity;
import com.verr1.synaxis.foundation.blockentity.CompanionPhysicsBlockEntity;
import com.verr1.synaxis.foundation.blockentity.NetworkBlockEntityAccess;
import com.verr1.synaxis.foundation.command.CommandRegistry;
import com.verr1.synaxis.foundation.physics.constraint.ConstraintAxis;
import com.verr1.synaxis.foundation.physics.constraint.spec.GenericConstraintSpec;
import com.verr1.synaxis.foundation.state.StateSchema;
import com.verr1.synaxis.foundation.state.SyncTarget;
import com.verr1.synaxis.foundation.ui.UiSchema;
import net.minecraft.network.chat.Component;
import net.minecraft.world.level.Level;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

import java.util.EnumSet;
import java.util.Optional;

@Mixin(value = AbstractDynamicMotorBlockEntity.class, remap = false)
public abstract class AbstractDynamicMotorBlockEntityMixin implements RotorIsolationAccess {
    @Unique
    private boolean rotoraddon$isolationEnabled;

    @Override
    public boolean rotoraddon$isolationEnabled() {
        return rotoraddon$isolationEnabled;
    }

    @Override
    public void rotoraddon$setIsolationEnabled(boolean enabled) {
        if (rotoraddon$isolationEnabled == enabled) {
            return;
        }
        rotoraddon$isolationEnabled = enabled;

        NetworkBlockEntityAccess access = (NetworkBlockEntityAccess) (Object) this;
        access.markStateDirty(RotorIsolationState.ISOLATE_OFF_AXIS_REACTION);
        access.setChanged();

        if (!enabled) {
            Level level = access.getLevel();
            if (level != null && !level.isClientSide) {
                RotorIsolationRuntime.unregister(level.dimension(), access.getBlockPos());
            }
        }
    }

    @Inject(method = "defineCompanionState", at = @At("RETURN"), remap = false)
    private void rotoraddon$addState(StateSchema.Builder schema, CallbackInfo ci) {
        if (!rotoraddon$isTargetMotor()) {
            return;
        }
        schema.field(RotorIsolationState.ISOLATE_OFF_AXIS_REACTION)
                .persistent()
                .editable()
                .sync(SyncTarget.UI)
                .bind(
                        this::rotoraddon$isolationEnabled,
                        this::rotoraddon$setIsolationEnabled
                );
    }

    @Inject(method = "defineCompanionCommands", at = @At("RETURN"), remap = false)
    private void rotoraddon$addCommand(CommandRegistry commands, CallbackInfo ci) {
        if (rotoraddon$isTargetMotor()) {
            commands.registerSetField(
                    RotorIsolationState.SET_ISOLATE_OFF_AXIS_REACTION,
                    RotorIsolationState.ISOLATE_OFF_AXIS_REACTION
            );
        }
    }

    @Inject(method = "defineUi", at = @At("RETURN"), remap = false)
    private void rotoraddon$addUi(UiSchema.Builder builder, CallbackInfo ci) {
        if (!rotoraddon$isTargetMotor()) {
            return;
        }
        builder.page("control")
                .group("rotoraddon", Component.translatable("ui.rotoraddon.group"))
                .toggle(RotorIsolationState.ISOLATE_OFF_AXIS_REACTION)
                .id("rotoraddon_off_axis_reaction_isolation")
                .label(Component.translatable("ui.rotoraddon.isolate_off_axis_reaction"))
                .tooltip(Component.translatable("ui.rotoraddon.isolate_off_axis_reaction.tooltip"))
                .command(RotorIsolationState.SET_ISOLATE_OFF_AXIS_REACTION);
    }

    @Inject(method = "motorConstraintSpec", at = @At("RETURN"), cancellable = true, remap = false)
    private void rotoraddon$changeConstraintAxes(
            CompanionPhysicsBlockEntity.ResolvedBodies bodies,
            CompanionPhysicsBlockEntity.ConnectionIntent intent,
            com.verr1.synaxis.foundation.physics.control.motor.DynamicMotorConfig config,
            boolean lockActive,
            double lockAngle,
            double speed,
            CallbackInfoReturnable<GenericConstraintSpec> callback
    ) {
        if (!rotoraddon$isTargetMotor() || !rotoraddon$isolationEnabled) {
            return;
        }

        GenericConstraintSpec original = callback.getReturnValue();
        if (original == null) {
            return;
        }

        // Keep all translation axes locked. Keep the shaft axis locked while
        // Synaxis is in lock mode; otherwise leave shaft rotation free.
        // The two transverse angular axes are intentionally unlocked and are
        // held by the one-sided stabilizer on body B.
        EnumSet<ConstraintAxis> lockedAxes = EnumSet.of(
                ConstraintAxis.LINEAR_X,
                ConstraintAxis.LINEAR_Y,
                ConstraintAxis.LINEAR_Z
        );
        if (lockActive) {
            lockedAxes.add(ConstraintAxis.ANGULAR_X);
        }

        callback.setReturnValue(new GenericConstraintSpec(
                original.bodyA(),
                original.bodyB(),
                original.anchorA(),
                original.anchorB(),
                original.frameA(),
                original.frameB(),
                lockedAxes
        ));
    }

    @Inject(method = "companionServerTick", at = @At("RETURN"), remap = false)
    private void rotoraddon$refreshRuntimeEntry(CallbackInfo ci) {
        if (!rotoraddon$isTargetMotor()) {
            return;
        }

        NetworkBlockEntityAccess access = (NetworkBlockEntityAccess) (Object) this;
        Level level = access.getLevel();
        if (level == null || level.isClientSide || !rotoraddon$isolationEnabled || access.isRemoved()) {
            if (level != null && !level.isClientSide) {
                RotorIsolationRuntime.unregister(level.dimension(), access.getBlockPos());
            }
            return;
        }

        Optional<com.verr1.synaxis.foundation.physics.constraint.spec.ConstraintSpec> current =
                ((CompanionPhysicsBlockEntity) (Object) this).constraintSpec("rotary");
        if (current.isPresent() && current.get() instanceof GenericConstraintSpec generic) {
            RotorIsolationRuntime.update(level.dimension(), access.getBlockPos(), generic);
        } else {
            RotorIsolationRuntime.unregister(level.dimension(), access.getBlockPos());
        }
    }

    @Inject(method = {"remove", "destroy"}, at = @At("HEAD"), remap = false)
    private void rotoraddon$removeRuntimeEntry(CallbackInfo ci) {
        if (!rotoraddon$isTargetMotor()) {
            return;
        }
        NetworkBlockEntityAccess access = (NetworkBlockEntityAccess) (Object) this;
        Level level = access.getLevel();
        if (level != null && !level.isClientSide) {
            RotorIsolationRuntime.unregister(level.dimension(), access.getBlockPos());
        }
    }

    @Unique
    private boolean rotoraddon$isTargetMotor() {
        return (Object) this instanceof DynamicRevoluteMotorBlockEntity;
    }
}
