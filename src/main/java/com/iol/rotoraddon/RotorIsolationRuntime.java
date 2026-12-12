package com.iol.rotoraddon;

import com.verr1.synaxis.foundation.physics.BodyId;
import com.verr1.synaxis.foundation.physics.PhysicsBodyView;
import com.verr1.synaxis.foundation.physics.PhysicsForceSink;
import com.verr1.synaxis.foundation.physics.SynaxisPhysics;
import com.verr1.synaxis.foundation.physics.constraint.spec.GenericConstraintSpec;
import com.verr1.synaxis.foundation.physics.event.PhysicsSubstepContext;
import com.verr1.synaxis.foundation.physics.event.PhysicsSubstepEvents;
import com.verr1.synaxis.foundation.physics.event.PhysicsSubstepPhase;
import net.minecraft.core.BlockPos;
import net.minecraft.resources.ResourceKey;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.world.level.Level;
import org.joml.Quaterniond;
import org.joml.Quaterniondc;
import org.joml.Vector3d;

import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentMap;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Server-physics side stabilizer for enabled Dynamic Revolute Motors.
 *
 * The motor constraint leaves the transverse angular axes unlocked. This
 * controller supplies the missing support torque to the rotor body only,
 * never to the motor base body.
 */
public final class RotorIsolationRuntime {
    private static final ResourceLocation LISTENER_ID = ResourceLocation.fromNamespaceAndPath(
            RotorAddon.MOD_ID, "transverse_rotor_stabilizer"
    );
    private static final AtomicBoolean REGISTERED = new AtomicBoolean(false);
    private static final ConcurrentMap<ResourceKey<Level>, ConcurrentMap<BlockPos, Entry>> ENTRIES =
            new ConcurrentHashMap<>();

    // Critically damped small-angle controller. These are angular natural
    // frequency (rad/s) and damping ratio, not arbitrary per-tick constants.
    private static final double NATURAL_FREQUENCY = 8.0;
    private static final double DAMPING_RATIO = 1.0;
    private static final double MIN_INERTIA = 0.1;
    private static final double MAX_INERTIA = 100_000.0;
    private static final double MAX_TORQUE = 1_000_000.0;
    private static final double EPSILON = 1.0e-9;

    private RotorIsolationRuntime() {
    }

    public static void register() {
        if (!REGISTERED.compareAndSet(false, true)) {
            return;
        }

        try {
            PhysicsSubstepEvents events = SynaxisPhysics.substepEvents();
            events.register(
                    LISTENER_ID,
                    PhysicsSubstepPhase.AFTER_CONTROLS,
                    100,
                    RotorIsolationRuntime::onSubstep
            );
        } catch (RuntimeException exception) {
            REGISTERED.set(false);
            throw exception;
        }
    }

    public static void update(ResourceKey<Level> dimension, BlockPos motorPos, GenericConstraintSpec spec) {
        if (dimension == null || motorPos == null || spec == null) {
            return;
        }
        if (spec.bodyA() == null || spec.bodyB() == null || spec.bodyA().equals(spec.bodyB())) {
            unregister(dimension, motorPos);
            return;
        }

        Entry entry = new Entry(
                spec.bodyA(),
                spec.bodyB(),
                new Quaterniond(spec.frameA()),
                new Quaterniond(spec.frameB())
        );
        ENTRIES.computeIfAbsent(dimension, ignored -> new ConcurrentHashMap<>())
                .put(motorPos.immutable(), entry);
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

    private static void onSubstep(PhysicsSubstepContext context) {
        if (!context.canApplyForces()) {
            return;
        }

        ConcurrentMap<BlockPos, Entry> dimensionEntries = ENTRIES.get(context.dimension());
        if (dimensionEntries == null || dimensionEntries.isEmpty()) {
            return;
        }

        dimensionEntries.forEach((motorPos, entry) -> stabilizeOne(context, dimensionEntries, motorPos, entry));
    }

    private static void stabilizeOne(
            PhysicsSubstepContext context,
            ConcurrentMap<BlockPos, Entry> dimensionEntries,
            BlockPos motorPos,
            Entry entry
    ) {
        PhysicsBodyView base = context.body(entry.bodyA()).orElse(null);
        PhysicsBodyView rotor = context.body(entry.bodyB()).orElse(null);
        if (base == null || rotor == null || base.isEmpty() || rotor.isEmpty()) {
            // Bodies disappearing means the assembly was unloaded/disassembled.
            dimensionEntries.remove(motorPos, entry);
            return;
        }

        Quaterniond baseJointWorld = new Quaterniond(base.orientation())
                .mul(entry.frameA())
                .normalize();
        Quaterniond rotorJointWorld = new Quaterniond(rotor.orientation())
                .mul(entry.frameB())
                .normalize();

        // The motor shaft is local +X in Synaxis' GenericConstraintSpec.
        // Decompose relative joint orientation into swing (transverse tilt)
        // and twist (rotation about the shaft). Only swing is corrected.
        Quaterniond relative = new Quaterniond(baseJointWorld)
                .conjugate()
                .mul(rotorJointWorld)
                .normalize();

        double twistLength = Math.sqrt(relative.x * relative.x + relative.w * relative.w);
        Quaterniond twist = new Quaterniond();
        if (twistLength > EPSILON) {
            twist.set(relative.x / twistLength, 0.0, 0.0, relative.w / twistLength);
        }

        Quaterniond swing = new Quaterniond(relative)
                .mul(new Quaterniond(twist).conjugate())
                .normalize();
        if (swing.w < 0.0) {
            swing.set(-swing.x, -swing.y, -swing.z, -swing.w);
        }

        double vectorLength = Math.sqrt(
                swing.x * swing.x + swing.y * swing.y + swing.z * swing.z
        );
        Vector3d angleErrorWorld = new Vector3d();
        if (vectorLength > EPSILON) {
            double angle = 2.0 * Math.atan2(vectorLength, Math.max(0.0, swing.w));
            Vector3d localError = new Vector3d(
                    swing.x / vectorLength,
                    swing.y / vectorLength,
                    swing.z / vectorLength
            ).mul(angle);
            baseJointWorld.transform(localError, angleErrorWorld);
        }

        Vector3d shaftAxisWorld = baseJointWorld
                .transform(new Vector3d(1.0, 0.0, 0.0), new Vector3d())
                .normalize();
        Vector3d relativeOmega = new Vector3d(rotor.omega()).sub(base.omega());
        Vector3d transverseOmega = new Vector3d(relativeOmega)
                .fma(-relativeOmega.dot(shaftAxisWorld), shaftAxisWorld);

        if (angleErrorWorld.lengthSquared() < 1.0e-12
                && transverseOmega.lengthSquared() < 1.0e-12) {
            return;
        }

        double inertiaTrace = rotor.inertiaTensor().m00()
                + rotor.inertiaTensor().m11()
                + rotor.inertiaTensor().m22();
        double effectiveInertia = inertiaTrace / 3.0;
        if (!Double.isFinite(effectiveInertia) || effectiveInertia <= 0.0) {
            effectiveInertia = Math.max(MIN_INERTIA, rotor.mass() * 0.25);
        }
        effectiveInertia = Math.max(MIN_INERTIA, Math.min(MAX_INERTIA, effectiveInertia));

        double kp = effectiveInertia * NATURAL_FREQUENCY * NATURAL_FREQUENCY;
        double kd = 2.0 * DAMPING_RATIO * NATURAL_FREQUENCY * effectiveInertia;
        Vector3d torque = angleErrorWorld.mul(-kp).fma(-kd, transverseOmega);

        double torqueLimit = Math.min(MAX_TORQUE, Math.max(10.0, effectiveInertia * 120.0));
        double torqueLength = torque.length();
        if (!Double.isFinite(torqueLength)) {
            return;
        }
        if (torqueLength > torqueLimit && torqueLength > EPSILON) {
            torque.mul(torqueLimit / torqueLength);
        }

        PhysicsForceSink forceSink = context.forces(entry.bodyB()).orElse(null);
        if (forceSink != null) {
            // Intentionally one-sided: no equal-and-opposite torque is applied to base.
            forceSink.applyWorldTorque(torque);
        }
    }

    private record Entry(
            BodyId bodyA,
            BodyId bodyB,
            Quaterniondc frameA,
            Quaterniondc frameB
    ) {
    }
}
