package com.iol.rotoraddon;

import com.iol.rotoraddon.mixin.access.SableConstraintAccessAccess;
import com.iol.rotoraddon.mixin.access.SableGenericConstraintHandleAccess;
import com.verr1.synaxis.foundation.physics.BodyId;
import com.verr1.synaxis.foundation.physics.PhysicsForceSink;
import com.verr1.synaxis.foundation.physics.SynaxisPhysics;
import com.verr1.synaxis.foundation.physics.constraint.ConstraintAccess;
import com.verr1.synaxis.foundation.physics.constraint.ConstraintKey;
import com.verr1.synaxis.foundation.physics.constraint.ConstraintRuntimeBinding;
import com.verr1.synaxis.foundation.physics.constraint.graph.ConstraintRuntime;
import com.verr1.synaxis.foundation.physics.constraint.spec.GenericConstraintSpec;
import com.verr1.synaxis.foundation.physics.event.PhysicsSubstepContext;
import com.verr1.synaxis.foundation.physics.event.PhysicsSubstepEvents;
import com.verr1.synaxis.foundation.physics.event.PhysicsSubstepPhase;
import net.minecraft.core.BlockPos;
import net.minecraft.resources.ResourceKey;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.world.level.Level;
import org.joml.Quaterniond;
import org.joml.Vector3d;

import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentMap;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Cancels only the transverse angular impulse that Synaxis' native revolute
 * constraint applies to the motor base. The native constraint itself is never
 * modified: it remains a real revolute joint with its normal locked axes.
 *
 * Rapier exposes the last solved joint impulse after a physics step. Synaxis
 * does not allow forces to be submitted in AFTER_STEP, so the exact opposite
 * base-body impulse is queued and applied at the next BEFORE_CONTROLS phase.
 * This introduces at most one physics-step of response latency.
 */
public final class RotorIsolationRuntime {
    private static final ResourceLocation APPLY_LISTENER_ID = ResourceLocation.fromNamespaceAndPath(
            RotorAddon.MOD_ID, "apply_transverse_reaction_compensation"
    );
    private static final ResourceLocation CAPTURE_LISTENER_ID = ResourceLocation.fromNamespaceAndPath(
            RotorAddon.MOD_ID, "capture_transverse_joint_impulse"
    );
    private static final AtomicBoolean REGISTERED = new AtomicBoolean(false);
    private static final ConcurrentMap<ResourceKey<Level>, ConcurrentMap<BlockPos, Entry>> ENTRIES =
            new ConcurrentHashMap<>();
    private static final double IMPULSE_EPSILON_SQUARED = 1.0e-16;

    private RotorIsolationRuntime() {
    }

    public static void register() {
        if (!REGISTERED.compareAndSet(false, true)) {
            return;
        }

        PhysicsSubstepEvents events = SynaxisPhysics.substepEvents();
        try {
            events.register(
                    APPLY_LISTENER_ID,
                    PhysicsSubstepPhase.BEFORE_CONTROLS,
                    -100,
                    RotorIsolationRuntime::applyPendingCompensation
            );
            events.register(
                    CAPTURE_LISTENER_ID,
                    PhysicsSubstepPhase.AFTER_STEP,
                    100,
                    RotorIsolationRuntime::captureSolvedImpulse
            );
        } catch (RuntimeException exception) {
            events.unregister(APPLY_LISTENER_ID, PhysicsSubstepPhase.BEFORE_CONTROLS);
            events.unregister(CAPTURE_LISTENER_ID, PhysicsSubstepPhase.AFTER_STEP);
            REGISTERED.set(false);
            throw exception;
        }
    }

    public static void update(
            ResourceKey<Level> dimension,
            BlockPos motorPos,
            ConstraintKey constraintKey,
            GenericConstraintSpec spec
    ) {
        if (dimension == null || motorPos == null || constraintKey == null || spec == null) {
            return;
        }
        if (spec.bodyA() == null || spec.bodyB() == null || spec.bodyA().equals(spec.bodyB())) {
            unregister(dimension, motorPos);
            return;
        }

        ConcurrentMap<BlockPos, Entry> dimensionEntries = ENTRIES.computeIfAbsent(
                dimension,
                ignored -> new ConcurrentHashMap<>()
        );
        BlockPos immutablePos = motorPos.immutable();
        dimensionEntries.compute(immutablePos, (ignored, previous) -> {
            if (previous != null
                    && previous.bodyA.equals(spec.bodyA())
                    && previous.bodyB.equals(spec.bodyB())
                    && previous.constraintKey.equals(constraintKey)) {
                previous.frameA = new Quaterniond(spec.frameA());
                return previous;
            }
            return new Entry(
                    spec.bodyA(),
                    spec.bodyB(),
                    constraintKey,
                    new Quaterniond(spec.frameA())
            );
        });
    }

    public static void unregister(ResourceKey<Level> dimension, BlockPos motorPos) {
        if (dimension == null || motorPos == null) {
            return;
        }
        ConcurrentMap<BlockPos, Entry> dimensionEntries = ENTRIES.get(dimension);
        if (dimensionEntries == null) {
            return;
        }
        dimensionEntries.remove(motorPos);
        if (dimensionEntries.isEmpty()) {
            ENTRIES.remove(dimension, dimensionEntries);
        }
    }

    private static void applyPendingCompensation(PhysicsSubstepContext context) {
        if (!context.canApplyForces()) {
            return;
        }

        ConcurrentMap<BlockPos, Entry> dimensionEntries = ENTRIES.get(context.dimension());
        if (dimensionEntries == null || dimensionEntries.isEmpty()) {
            return;
        }

        dimensionEntries.forEach((motorPos, entry) -> {
            Vector3d pending = entry.pendingBaseImpulse.getAndSet(null);
            if (pending == null || pending.lengthSquared() <= IMPULSE_EPSILON_SQUARED) {
                return;
            }

            PhysicsForceSink forceSink = context.forces(entry.bodyA).orElse(null);
            if (forceSink != null) {
                // The vector is already in body-A local coordinates and is an
                // impulse (N·m·s), not a torque in N·m.
                forceSink.applyLocalTorqueImpulse(pending);
            }
        });
    }

    private static void captureSolvedImpulse(PhysicsSubstepContext context) {
        ConcurrentMap<BlockPos, Entry> dimensionEntries = ENTRIES.get(context.dimension());
        if (dimensionEntries == null || dimensionEntries.isEmpty()) {
            return;
        }

        ConstraintAccess constraints = SynaxisPhysics.constraints();
        if (!(constraints instanceof SableConstraintAccessAccess access)) {
            clearPending(dimensionEntries);
            return;
        }

        ConstraintRuntime runtime = access.rotoraddon$getMirror();
        dimensionEntries.forEach((motorPos, entry) -> {
            ConstraintRuntimeBinding binding = runtime.activeBinding(entry.constraintKey, false).orElse(null);
            if (!(binding instanceof SableGenericConstraintHandleAccess handle)) {
                entry.pendingBaseImpulse.set(null);
                return;
            }

            Vector3d linearImpulse = new Vector3d();
            Vector3d angularImpulse = new Vector3d();
            handle.rotoraddon$getJointImpulses(linearImpulse, angularImpulse);

            // Dynamic Revolute Motor's shaft is joint-frame +X. Do not cancel
            // its axial motor/counter-torque; only isolate transverse Y/Z.
            angularImpulse.x = 0.0;
            if (!Double.isFinite(angularImpulse.y)
                    || !Double.isFinite(angularImpulse.z)
                    || angularImpulse.lengthSquared() <= IMPULSE_EPSILON_SQUARED) {
                entry.pendingBaseImpulse.set(null);
                return;
            }

            // Rapier's joint impulse is expressed in frame-A coordinates.
            // Its solver applies +J to body A and -J to body B. Apply -J to
            // body A on the next force-capable phase to cancel that reaction.
            Vector3d baseLocalCompensation = new Vector3d(angularImpulse)
                    .negate();
            entry.frameA.transform(baseLocalCompensation);
            entry.pendingBaseImpulse.set(baseLocalCompensation);
        });
    }

    private static void clearPending(ConcurrentMap<BlockPos, Entry> entries) {
        entries.values().forEach(entry -> entry.pendingBaseImpulse.set(null));
    }

    private static final class Entry {
        private final BodyId bodyA;
        private final BodyId bodyB;
        private final ConstraintKey constraintKey;
        private volatile Quaterniond frameA;
        private final AtomicReference<Vector3d> pendingBaseImpulse = new AtomicReference<>();

        private Entry(BodyId bodyA, BodyId bodyB, ConstraintKey constraintKey, Quaterniond frameA) {
            this.bodyA = bodyA;
            this.bodyB = bodyB;
            this.constraintKey = constraintKey;
            this.frameA = frameA;
        }
    }
}
