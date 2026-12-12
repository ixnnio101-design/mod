# Rotor Isolation (Synaxis add-on)

Experimental add-on for Minecraft 1.21.1 / NeoForge 21.1.255 / Synaxis 1.6.3.

## What the option does

The **Isolate transverse reaction** toggle is added to the settings page of the
Synaxis **Dynamic Revolute Motor** only.

When enabled, the motor's physical constraint keeps the three linear axes
locked but does not constrain the two angular axes transverse to the shaft.
A substep PD stabilizer then applies correction torque to the rotor/companion
body only. It removes the transverse angular reaction from the motor base while
keeping the rotor frame aligned with the base. Rotation about the shaft remains
free in normal operation and locked when Synaxis lock mode is active.

This does **not** disable linear joint forces, gravity, aerodynamic forces, or
the motor's axial counter-torque. The existing Synaxis counter-torque option
continues to control the latter.

## Installation

1. Install NeoForge for Minecraft 1.21.1.
2. Install Synaxis 1.6.3 and its required dependencies.
3. Put `rotor-isolation-*.jar` into the `mods` folder on both client and server.

The add-on does not bundle Synaxis or its libraries.

## Build

Use Java 21 and Gradle 8.14.4:

```bash
gradle build
```

The GitHub Actions workflow builds the JAR on push, pull request, and manual
workflow dispatch.

## Experimental status

This first prototype changes the angular constraint axes and uses a one-sided
PD stabilizer. It must be tested in a live world with the target Synaxis/Sable
physics build. The stabilizer frequency and torque clamp are code constants
at this stage; they may need tuning for the mass and inertia of a particular
rotor assembly.
