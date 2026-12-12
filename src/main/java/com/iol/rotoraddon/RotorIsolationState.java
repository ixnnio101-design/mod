package com.iol.rotoraddon;

import com.verr1.synaxis.foundation.command.CommandKey;
import com.verr1.synaxis.foundation.state.StateKey;
import net.minecraft.resources.ResourceLocation;

public final class RotorIsolationState {
    public static final StateKey<Boolean> ISOLATE_OFF_AXIS_REACTION = StateKey.bool(
            ResourceLocation.fromNamespaceAndPath(RotorAddon.MOD_ID, "isolate_off_axis_reaction"),
            false
    );

    public static final CommandKey<Boolean> SET_ISOLATE_OFF_AXIS_REACTION = CommandKey.fromState(
            ResourceLocation.fromNamespaceAndPath(RotorAddon.MOD_ID, "set_isolate_off_axis_reaction"),
            ISOLATE_OFF_AXIS_REACTION
    );

    private RotorIsolationState() {
    }
}
