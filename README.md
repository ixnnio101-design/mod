# Rotor Reaction Isolation

Experimental Synaxis add-on for Minecraft 1.21.1 / NeoForge 21.1.255 / Synaxis 1.6.3.

> **Do not use version 0.1.0-alpha.** That build incorrectly unlocked the hinge's transverse angular axes and could make the rotor assembly behave as if it were detached.
>
> **Do not use version 0.2.0-alpha.** That build placed ordinary accessor interfaces inside the Mixin package, which caused an `IllegalClassLoadError` during Synaxis initialization.
>
> **Version 0.2.1-alpha is not suitable for the intended helicopter test.** It compensated only the transverse Y/Z angular impulse and deliberately discarded the shaft-axis component. That left axial rotor reaction torque untouched.

## What the toggle does

The toggle is added to the control page of the Synaxis **Dynamic Revolute Motor**.

The add-on does **not** replace or edit the motor's `GenericConstraintSpec`. Synaxis keeps its native revolute constraint and all of its normal locked axes: linear X/Y/Z and angular Y/Z, with angular X free for shaft rotation during normal operation (or locked by Synaxis lock mode).

When enabled, the add-on reads the native joint's solved angular impulse after a physics step, negates all three angular components, converts the impulse from joint-frame coordinates into body A's local coordinates, and submits the opposite angular impulse to the motor base. Unlike 0.2.1-alpha, the X component is no longer discarded, so shaft-axis reaction is included.

Synaxis marks AFTER_STEP as read-only for force submission. Therefore, the compensation is queued and applied at the next BEFORE_CONTROLS phase. There is still a one-physics-step response delay; this is not a same-step reactionless joint implementation.

The add-on compensates angular impulse reported by the native Dynamic Revolute Motor joint. It does not cancel linear joint forces or aerodynamic forces acting directly on the craft. It requires an in-game physics test before it can be considered verified.

## Compatibility

- Minecraft 1.21.1
- NeoForge 21.1.255+
- Synaxis 1.6.3
- Java 21

The add-on does not bundle Synaxis, Sable, or their libraries.

## Build

Use Java 21 and Gradle 8.14.4 or newer compatible with ModDevGradle 2.x.

Run `gradle build` from the project directory.

GitHub Actions builds the JAR on push, pull request, and manual workflow dispatch.
