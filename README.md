# Rotor Reaction Isolation

Experimental Synaxis add-on for Minecraft 1.21.1 / NeoForge 21.1.255 / Synaxis 1.6.3.

> **Do not use version 0.1.0-alpha.** That build incorrectly unlocked the hinge's transverse angular axes and could make the rotor assembly behave as if it were detached.
>
> **Do not use version 0.2.0-alpha.** That build placed ordinary accessor interfaces inside the Mixin package, which caused an `IllegalClassLoadError` during Synaxis initialization. Version 0.2.1-alpha moves those interfaces outside the Mixin package.

## What the toggle does

The **Compensate transverse reaction** toggle is added to the control page of the Synaxis **Dynamic Revolute Motor**.

The add-on does **not** replace or edit the motor's `GenericConstraintSpec`. Synaxis keeps its native revolute constraint and all of its normal locked axes: linear X/Y/Z and angular Y/Z, with angular X free for shaft rotation during normal operation (or locked by Synaxis lock mode).

When enabled, the add-on reads the native joint's solved angular impulse after a physics step, keeps only the two transverse components (joint-frame Y/Z), converts that impulse into the base body's local coordinates, and applies the equal-and-opposite torque impulse to the motor base. The axial X component is deliberately left alone so the motor's axial reaction/counter-torque behavior remains controlled by Synaxis.

Synaxis marks AFTER_STEP as read-only for force submission. Therefore, the compensation is queued and applied at the next BEFORE_CONTROLS phase. There is a one-physics-step response delay; this is not a same-step reactionless joint implementation.

This does not cancel linear joint forces or aerodynamic forces on the rotor assembly. It only compensates the transverse angular reaction reported by the Dynamic Revolute Motor's native joint.

## Compatibility

- Minecraft 1.21.1
- NeoForge 21.1.255
- Synaxis 1.6.3
- Java 21

The add-on does not bundle Synaxis, Sable, or their libraries.

## Build

Use Java 21 and Gradle 8.14.4 or newer compatible with ModDevGradle 2.x.

Run `gradle build` from the project directory.

GitHub Actions builds the JAR on push, pull request, and manual workflow dispatch. Current package-layout fix: `c85cf26f9970878e593893560da766f5220d104f`.

## Test status

The source is checked against the Synaxis 1.6.3 bytecode and the Rapier joint solver implementation. Version 0.2.1-alpha still requires an in-game physics test with the target NeoForge/Synaxis/Sable versions before it should be considered verified. Test first with a backup world and a simple two-body hinge, then with the helicopter.
