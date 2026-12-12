package com.iol.rotoraddon;

import net.neoforged.bus.api.IEventBus;
import net.neoforged.fml.ModLoadingContext;
import net.neoforged.fml.common.Mod;
import net.neoforged.fml.event.lifecycle.FMLCommonSetupEvent;

@Mod(RotorAddon.MOD_ID)
public final class RotorAddon {
    public static final String MOD_ID = "rotoraddon";

    public RotorAddon(IEventBus modEventBus) {
        modEventBus.addListener(this::onCommonSetup);
    }

    private void onCommonSetup(FMLCommonSetupEvent event) {
        event.enqueueWork(RotorIsolationRuntime::register);
    }
}
